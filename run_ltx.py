#!/usr/bin/env python3
"""Parameterized ComfyUI LTX-2.5 image-to-video runner.

Usage: python3 run_ltx.py <spec.json>

Spec fields:
  prompt       str  (motion/scene description; start from the first frame)
  seed         int
  prefix       str  (SaveVideo filename_prefix)
  first_frame  path to the conditioning image (required)
  seconds      optional clip length (default 10; frames snap to 8k+1 at 24fps)
  frames       optional explicit frame count (overrides seconds)
  width/height optional (default 512x768; must be divisible by 32)
  negative     optional (default: standard quality negative)
  sigmas       optional ManualSigmas override (distilled schedule by default)
  strength     optional LTXVImgToVideo strength (default 1.0)
  machine      "auto" (default) | a key from machines.json
               auto applies a time-of-day allocation rule (see
               VIDEO_WINDOWS below): a primary host around the clock,
               with a secondary host allowed only in the small hours.
               An explicit machine outside its allowed window is
               rejected.
  last_frame_out  optional path: save the clip's final frame as PNG
               (feed it as first_frame of the next clip to chain)
  out_dir      optional (default ~/workspace/comfyui)

Prints ONE JSON line on stdout: {ok, file, bytes, frame_sheet, machine,
prompt_id, duration_s, seed, frames, fps} or {ok:false, error}.
Progress goes to stderr. The frame sheet (PIL contact sheet of sampled
frames) is written next to the video for verification.
"""
import json, math, os, re, subprocess, sys, time, urllib.request, urllib.parse, uuid
from datetime import datetime, timezone, timedelta

import os
def _load_machines():
    """Machine map from $COMFYUI_MACHINES (JSON) or machines.json beside this file."""
    env = os.environ.get("COMFYUI_MACHINES")
    if env:
        return json.loads(env)
    cfg = os.path.join(os.path.dirname(os.path.abspath(__file__)), "machines.json")
    if os.path.exists(cfg):
        return json.load(open(cfg))
    return {"host1": "192.0.2.10", "host2": "192.0.2.11"}  # example; replace via config
MACHINES = _load_machines()
PROXY = os.environ.get("COMFYUI_PROXY", "")  # e.g. "http://proxy-host:3130"; empty = direct
opener = urllib.request.build_opener(
    urllib.request.ProxyHandler({"http": PROXY} if PROXY else {}))
JST = timezone(timedelta(hours=9))
FPS = 24

BANNED = (r'\bpins?\b', r'\bneedles?\b', r'\bspikes?\b', r'\bwrapp?(ed|ing|s)?\b',
          r'\bmirror\b')  # "mirror" literalises into a second person in LTX

DEFAULT_NEGATIVE = ("worst quality, blurry, distorted, deformed, low quality, "
                    "jpeg artifacts, watermark, text, static image, frozen motion")
DEFAULT_SIGMAS = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"

def log(*a):
    print(*a, file=sys.stderr, flush=True)

def fail(msg, **extra):
    print(json.dumps({"ok": False, "error": msg, **extra}))
    sys.exit(1)

PREFIX_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
SAFE_FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
REF_EXTS = {".png", ".jpg", ".jpeg", ".webp"}

class SpecError(ValueError):
    pass

def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)

def _is_num(v):
    return (isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(v))

def validate_safe_filename(name, what="filename"):
    """Reject path traversal / header injection in server- or spec-supplied names."""
    if not isinstance(name, str) or not name or name in (".", ".."):
        raise SpecError(f"invalid {what}: {name!r}")
    if name != os.path.basename(name) or "/" in name or "\\" in name:
        raise SpecError(f"invalid {what} (path separators not allowed): {name!r}")
    if any(c in name for c in '\r\n"\x00'):
        raise SpecError(f"invalid {what}: {name!r}")
    if not SAFE_FILE_RE.match(name):
        raise SpecError(f"invalid {what} (allowed: A-Za-z0-9._-): {name!r}")
    return name

def safe_join(out_dir, filename):
    validate_safe_filename(filename, "output filename")
    out_real = os.path.realpath(out_dir)
    dest = os.path.realpath(os.path.join(out_real, filename))
    if os.path.commonpath([out_real, dest]) != out_real or dest == out_real:
        raise SpecError(f"output filename escapes out_dir: {filename!r}")
    if os.path.islink(os.path.join(out_dir, filename)):
        raise SpecError(f"refusing to write through symlink: {filename!r}")
    return dest

def atomic_write(dest, blob):
    tmp = f"{dest}.tmp-{uuid.uuid4().hex}"
    try:
        with open(tmp, "xb") as f:
            f.write(blob)
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

def validate_spec(spec):
    if not isinstance(spec, dict):
        raise SpecError("spec must be a JSON object")
    if not isinstance(spec.get("prompt"), str) or not spec["prompt"].strip():
        raise SpecError("prompt must be a non-empty string")
    if not _is_int(spec.get("seed")) or not (0 <= spec["seed"] <= 2**63 - 1):
        raise SpecError(f"seed must be an int in [0, 2**63), got {spec.get('seed')!r}")
    if not isinstance(spec.get("prefix"), str) or not PREFIX_RE.match(spec["prefix"]):
        raise SpecError(f"prefix must match {PREFIX_RE.pattern}, got {spec.get('prefix')!r}")
    first = spec.get("first_frame")
    if not isinstance(first, str) or not os.path.isfile(os.path.expanduser(first)):
        raise SpecError(f"first_frame not found: {first!r}")
    if os.path.splitext(first)[1].lower() not in REF_EXTS:
        raise SpecError(f"first_frame extension must be one of {sorted(REF_EXTS)}: {first!r}")
    machine = spec.get("machine", "auto")
    if machine != "auto" and machine not in MACHINES:
        raise SpecError(f"machine must be 'auto' or one of {sorted(MACHINES)}, got {machine!r}")
    for k in ("width", "height"):
        if k in spec and (not _is_int(spec[k]) or not (16 <= spec[k] <= 8192)
                          or spec[k] % 32):
            raise SpecError(f"{k} must be an int in [16, 8192] divisible by 32, got {spec[k]!r}")
    if "seconds" in spec and (not _is_num(spec["seconds"]) or spec["seconds"] <= 0):
        raise SpecError(f"seconds must be a positive number, got {spec['seconds']!r}")
    if "frames" in spec and (not _is_int(spec["frames"]) or spec["frames"] <= 0):
        raise SpecError(f"frames must be a positive int, got {spec['frames']!r}")
    if "strength" in spec and not _is_num(spec["strength"]):
        raise SpecError(f"strength must be a finite number, got {spec['strength']!r}")
    for k in ("negative", "sigmas", "out_dir", "last_frame_out"):
        if k in spec and not isinstance(spec[k], str):
            raise SpecError(f"{k} must be a string")
    return spec

def http_json(url, payload=None, timeout=30):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    with opener.open(req, timeout=timeout) as r:
        return json.load(r)

# Time-of-day video allocation: keys are (start_hour, end_hour) in local
# time; the secondary host joins only in the small hours so daytime
# capacity stays predictable. Adjust to your fleet.
VIDEO_PRIMARY = os.environ.get("COMFYUI_VIDEO_PRIMARY", "host2")
VIDEO_SECONDARY = os.environ.get("COMFYUI_VIDEO_SECONDARY", "host1")
def allowed_machines(now_local):
    h = now_local.hour
    if 1 <= h < 7:
        return [VIDEO_SECONDARY, VIDEO_PRIMARY]
    return [VIDEO_PRIMARY]

def pick_machine(want):
    allowed = allowed_machines(datetime.now(JST))
    if want and want != "auto":
        if want not in MACHINES:
            raise RuntimeError(f"unknown machine {want!r}")
        if want not in allowed:
            raise RuntimeError(
                f"{want} is outside the video allocation window now "
                f"(allowed: {allowed}); refusing to submit")
        return want
    best, best_load = None, None
    for name in allowed:
        ip = MACHINES[name]
        try:
            q = http_json(f"http://{ip}:8188/queue", timeout=10)
            load = len(q.get("queue_running", [])) + len(q.get("queue_pending", []))
        except Exception as e:
            log(f"{name}: unreachable ({e})")
            continue
        log(f"{name}: load {load}")
        if best_load is None or load < best_load:
            best, best_load = name, load
    if best is None:
        raise RuntimeError("no allowed machine reachable")
    return best

def upload_image(ip, path, unique_name):
    ext = os.path.splitext(unique_name)[1].lower()
    if ext not in REF_EXTS:
        raise SpecError(f"upload extension must be one of {sorted(REF_EXTS)}: {unique_name!r}")
    stem = re.sub(r"[^A-Za-z0-9_-]", "_",
                  os.path.splitext(os.path.basename(unique_name))[0]) or "still"
    # Unique per upload (uuid) + overwrite=false: parallel jobs sharing a
    # basename can no longer clobber each other's start still.
    unique_name = validate_safe_filename(
        f"{stem}_{uuid.uuid4().hex}{ext}", "upload filename")
    boundary = uuid.uuid4().hex
    with open(path, "rb") as f:
        blob = f.read()
    body = b""
    body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{unique_name}\"\r\nContent-Type: image/png\r\n\r\n".encode()
    body += blob + b"\r\n"
    body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\nfalse\r\n".encode()
    body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"type\"\r\n\r\ninput\r\n".encode()
    body += f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(f"http://{ip}:8188/upload/image", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with opener.open(req, timeout=60) as r:
        stored = json.load(r).get("name")
    return validate_safe_filename(stored, "uploaded image name")

def frames_for(spec):
    if spec.get("frames"):
        return int(spec["frames"])
    n = round(spec.get("seconds", 10) * FPS)
    return max(9, (n - 1) // 8 * 8 + 1)  # LTX length convention: 8k+1

def build_workflow(spec, image_name, w, h, frames):
    return {
      "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors", "weight_dtype": "default"}},
      "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors", "device": "default", "type": "ltxv"}},
      "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": spec["prompt"]}},
      "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": spec.get("negative", DEFAULT_NEGATIVE)}},
      "5": {"class_type": "LTXVConditioning", "inputs": {"frame_rate": float(FPS), "negative": ["4", 0], "positive": ["3", 0]}},
      "7": {"class_type": "VAELoader", "inputs": {"vae_name": "ltx-2.5-audio-vae-bf16.safetensors"}},
      "8": {"class_type": "LTXVEmptyLatentAudio", "inputs": {"audio_vae": ["7", 0], "batch_size": 1, "frame_rate": 25, "frames_number": frames}},
      "9": {"class_type": "LTXVConcatAVLatent", "inputs": {"audio_latent": ["8", 0], "video_latent": ["23", 2]}},
      "10": {"class_type": "RandomNoise", "inputs": {"noise_seed": spec["seed"]}},
      "11": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler_ancestral"}},
      "12": {"class_type": "ManualSigmas", "inputs": {"sigmas": spec.get("sigmas", DEFAULT_SIGMAS)}},
      "13": {"class_type": "LTXVDualCFGGuider", "inputs": {"audio_cfg": 1.0, "model": ["1", 0], "negative": ["23", 1], "positive": ["23", 0], "video_cfg": 1.0}},
      "14": {"class_type": "SamplerCustomAdvanced", "inputs": {"guider": ["13", 0], "latent_image": ["9", 0], "noise": ["10", 0], "sampler": ["11", 0], "sigmas": ["12", 0]}},
      "15": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["14", 0]}},
      "16": {"class_type": "VAELoader", "inputs": {"vae_name": "ltx-2.5-video-vae-bf16.safetensors"}},
      "17": {"class_type": "VAEDecode", "inputs": {"samples": ["15", 0], "vae": ["16", 0]}},
      "18": {"class_type": "LTXVAudioVAEDecode", "inputs": {"audio_vae": ["7", 0], "samples": ["15", 1]}},
      "19": {"class_type": "CreateVideo", "inputs": {"audio": ["18", 0], "fps": float(FPS), "images": ["17", 0]}},
      "20": {"class_type": "SaveVideo", "inputs": {"codec": "auto", "filename_prefix": spec["prefix"], "format": "auto", "video": ["19", 0]}},
      "21": {"class_type": "LoadImage", "inputs": {"image": image_name}},
      "22": {"class_type": "LTXVPreprocess", "inputs": {"image": ["21", 0], "img_compression": 35}},
      "23": {"class_type": "LTXVImgToVideo", "inputs": {"positive": ["5", 0], "negative": ["5", 1], "vae": ["16", 0], "image": ["22", 0],
                                                         "width": w, "height": h, "length": frames, "batch_size": 1,
                                                         "strength": spec.get("strength", 1.0)}},
    }

def extract_frames(video_path, out_dir, stem, count=8):
    """Sample `count` frames evenly; return (frame_paths, sheet_path)."""
    from PIL import Image
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-count_frames", "-show_entries", "stream=nb_read_frames,r_frame_rate",
         "-of", "json", video_path], capture_output=True, text=True)
    total = None
    try:
        total = int(json.loads(probe.stdout)["streams"][0]["nb_read_frames"])
    except Exception:
        pass
    frames = []
    if total:
        picks = sorted({round(i * (total - 1) / (count - 1)) for i in range(count)})
    else:
        picks = list(range(count))
    for i, n in enumerate(picks):
        fp = os.path.join(out_dir, f"{stem}_frame_{i:02d}.png")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", video_path,
                        "-vf", f"select='eq(n\\,{n})'", "-frames:v", "1", fp],
                       check=True)
        frames.append(fp)
    imgs = [Image.open(f).convert("RGB") for f in frames]
    tw = 256
    thumbs = [im.resize((tw, round(im.height * tw / im.width))) for im in imgs]
    th = max(t.height for t in thumbs)
    sheet = Image.new("RGB", (tw * len(thumbs), th), "black")
    for i, t in enumerate(thumbs):
        sheet.paste(t, (i * tw, 0))
    sheet_path = os.path.join(out_dir, f"{stem}_sheet.png")
    sheet.save(sheet_path)
    return frames, sheet_path

def main():
    if len(sys.argv) != 2:
        fail("usage: run_ltx.py <spec.json>")
    with open(sys.argv[1]) as f:
        spec = validate_spec(json.load(f))
    for pat in BANNED:
        if re.search(pat, spec["prompt"], re.I):
            fail(f"banned word {pat!r} in prompt")
    w, h = spec.get("width", 512), spec.get("height", 768)
    frames = frames_for(spec)
    machine = pick_machine(spec.get("machine", "auto"))
    ip = MACHINES[machine]
    log(f"machine: {machine} ({ip}), frames: {frames}")

    from PIL import Image
    out_dir = os.path.expanduser(spec.get("out_dir", "~/workspace/comfyui"))
    os.makedirs(out_dir, exist_ok=True)
    input_png = os.path.join(
        out_dir, f"{spec['prefix']}_input_{spec['seed']}_{uuid.uuid4().hex}.png")
    with Image.open(os.path.expanduser(spec["first_frame"])) as im:
        im.convert("RGB").resize((w, h)).save(input_png)
    image_name = upload_image(ip, input_png, os.path.basename(input_png))
    log(f"uploaded first frame: {image_name}")

    wf = build_workflow(spec, image_name, w, h, frames)
    t0 = time.time()
    resp = http_json(f"http://{ip}:8188/prompt", {"prompt": wf, "client_id": f"run_ltx_{spec['seed']}"})
    pid = resp.get("prompt_id") if isinstance(resp, dict) else None
    if not pid:
        fail(f"submit failed, no prompt_id in response {resp!r}", machine=machine)
    log(f"submitted prompt_id={pid}")
    deadline = t0 + 3600
    while time.time() < deadline:
        hist = http_json(f"http://{ip}:8188/history/{pid}", timeout=20)
        entry = hist.get(pid)
        if entry:
            st = entry.get("status", {})
            if st.get("completed"):
                if st.get("status_str") != "success":
                    fail(f"job status {st.get('status_str')}",
                         machine=machine, prompt_id=pid)
                outs = []
                for node_out in entry.get("outputs", {}).values():
                    for key in ("videos", "gifs", "images"):
                        outs += node_out.get(key, [])
                if not outs:
                    fail("no video outputs", machine=machine, prompt_id=pid)
                vid = outs[0]
                if not isinstance(vid, dict):
                    fail(f"invalid video output entry {vid!r}",
                         machine=machine, prompt_id=pid)
                filename = validate_safe_filename(vid.get("filename"),
                                                  "output filename")
                subfolder = vid.get("subfolder", "")
                if not isinstance(subfolder, str) or (
                        subfolder and (".." in subfolder.split("/")
                                       or subfolder.startswith("/"))):
                    fail(f"invalid output subfolder {subfolder!r}",
                         machine=machine, prompt_id=pid)
                if vid.get("type", "output") not in ("output", "input", "temp"):
                    fail(f"invalid output type {vid.get('type')!r}",
                         machine=machine, prompt_id=pid)
                q = urllib.parse.urlencode({"filename": filename,
                                            "subfolder": subfolder,
                                            "type": vid.get("type", "output")})
                with opener.open(f"http://{ip}:8188/view?{q}", timeout=300) as r:
                    blob = r.read()
                dest = safe_join(out_dir, filename)
                atomic_write(dest, blob)
                size = os.path.getsize(dest)
                if size != len(blob):
                    fail(f"size mismatch fetched {len(blob)} vs disk {size}",
                         machine=machine, prompt_id=pid)
                stem = os.path.splitext(filename)[0]
                frame_paths, sheet = extract_frames(dest, out_dir, stem)
                result = {"ok": True, "file": dest, "bytes": size, "frame_sheet": sheet,
                          "machine": machine, "prompt_id": pid,
                          "duration_s": round(time.time() - t0, 1),
                          "seed": spec["seed"], "frames": frames, "fps": FPS}
                if spec.get("last_frame_out"):
                    lf = os.path.expanduser(spec["last_frame_out"])
                    subprocess.run(["ffmpeg", "-y", "-v", "error", "-sseof", "-0.1",
                                    "-i", dest, "-frames:v", "1", lf], check=True)
                    result["last_frame"] = lf
                print(json.dumps(result))
                return
        time.sleep(10)
    fail("timeout waiting for completion", machine=machine, prompt_id=pid)

if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        fail(f"{type(e).__name__}: {e}")

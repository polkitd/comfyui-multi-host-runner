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
  machine      "auto" (default) | "spark1" | "spark2"
               auto applies the video allocation rule by JST time of day:
               08:00-01:00 spark2 only; 01:00-07:00 least-loaded of
               spark1/spark2; 07:00-08:00 spark2. An explicit machine
               outside its allowed window is rejected.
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

DEFAULT_MACHINES = {"spark1": "192.0.2.20", "spark2": "192.0.2.21"}
MACHINES = dict(DEFAULT_MACHINES)  # replaced by load_machines() in main()
PROXY = "http://proxy.example:3130"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": PROXY}))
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
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
        fsync_dir(os.path.dirname(os.path.abspath(dest)))
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

HOST_RE = re.compile(r"^(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*$")
MAX_PIXELS = 4194304
MAX_BLOB_BYTES = 536870912

def validate_host(host, name="machine"):
    if not isinstance(host, str) or not HOST_RE.match(host) or ".." in host:
        raise SpecError(f"invalid host for {name}: {host!r}")
    return host

def load_machines(defaults):
    """Load config lazily (never at import) so bad config is a JSON error.
    COMFYUI_MACHINES: JSON object name->host. Or COMFYUI_MACHINES_FILE /
    machines.json next to this script: same shape. Falls back to defaults."""
    raw = os.environ.get("COMFYUI_MACHINES")
    data = None
    if raw:
        try:
            data = json.loads(raw)
        except Exception as e:
            raise SpecError(f"COMFYUI_MACHINES is not valid JSON: {e}")
    else:
        path = os.environ.get("COMFYUI_MACHINES_FILE") or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "machines.json")
        if os.path.isfile(path):
            try:
                with open(path) as f:
                    data = json.load(f)
            except Exception as e:
                raise SpecError(f"cannot load machines config {path}: {e}")
    if data is None:
        return {k: validate_host(v, k) for k, v in defaults.items()}
    if not isinstance(data, dict) or not data:
        raise SpecError("machines config must be a non-empty JSON object name->host")
    out = {}
    for k, v in data.items():
        if not isinstance(k, str) or not PREFIX_RE.match(k):
            raise SpecError(f"invalid machine name in config: {k!r}")
        out[k] = validate_host(v, k)
    return out

def read_limited(resp, limit=MAX_BLOB_BYTES):
    cl = resp.headers.get("Content-Length") if hasattr(resp, "headers") else None
    if cl is not None:
        try:
            if int(cl) > limit:
                raise SpecError(f"output too large: {cl} bytes (limit {limit})")
        except ValueError:
            raise SpecError(f"invalid Content-Length: {cl!r}")
    blob = resp.read(limit + 1)
    if len(blob) > limit:
        raise SpecError(f"output too large: >{limit} bytes")
    if not blob:
        raise SpecError("empty output blob")
    return blob

def select_output(entry, node_id, keys):
    """Prefer the known Save node; never silently take a preview/other node."""
    outputs = entry.get("outputs", {}) if isinstance(entry, dict) else {}
    node_out = outputs.get(str(node_id))
    if isinstance(node_out, dict):
        for key in keys:
            vals = node_out.get(key) or []
            if vals:
                return vals[0]
    raise SpecError(f"no output from expected save node {node_id} (keys {keys})")

def fsync_dir(path):
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass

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
    if "seconds" in spec and (not _is_num(spec["seconds"]) or not (0 < spec["seconds"] <= 60)):
        raise SpecError(f"seconds must be in (0, 60], got {spec['seconds']!r}")
    if "frames" in spec and (not _is_int(spec["frames"]) or not (9 <= spec["frames"] <= 1441)):
        raise SpecError(f"frames must be an int in [9, 1441], got {spec['frames']!r}")
    if "strength" in spec and (not _is_num(spec["strength"]) or not (0 <= spec["strength"] <= 2)):
        raise SpecError(f"strength must be in [0, 2], got {spec['strength']!r}")
    if len(spec["prompt"]) > 20000:
        raise SpecError("prompt too long (>20000 chars)")
    if len(spec["prefix"]) > 100:
        raise SpecError("prefix too long (>100 chars)")
    _w, _h = spec.get("width", 512), spec.get("height", 768)
    if _is_int(_w) and _is_int(_h) and _w * _h > MAX_PIXELS:
        raise SpecError(f"width*height {_w*_h} exceeds limit {MAX_PIXELS}")
    if "sigmas" in spec:
        if not isinstance(spec["sigmas"], str):
            raise SpecError("sigmas must be a string")
        try:
            _sig = [float(x) for x in spec["sigmas"].split(",") if x.strip() != ""]
        except ValueError:
            raise SpecError(f"sigmas must be comma-separated numbers: {spec['sigmas']!r}")
        if not (2 <= len(_sig) <= 100) or any(not (0 <= x <= 1) for x in _sig) or any(b > a for a, b in zip(_sig, _sig[1:])):
            raise SpecError("sigmas must be 2-100 non-increasing numbers in [0, 1]")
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

def allowed_machines(now_jst):
    h = now_jst.hour
    if 1 <= h < 7:
        return ["spark1", "spark2"]
    return ["spark2"]  # 08:00-01:00 and 07:00-08:00: spark2 only

def pick_machine(want):
    allowed = allowed_machines(datetime.now(JST))
    if want and want != "auto":
        if want not in MACHINES:
            raise RuntimeError(f"unknown machine {want!r} (video runs on spark1/spark2)")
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
        n = int(spec["frames"])
        return max(9, (n - 1) // 8 * 8 + 1)  # explicit frames snap to 8k+1 too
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
         "-of", "json", video_path], capture_output=True, text=True, timeout=120)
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
    global MACHINES
    MACHINES = load_machines(DEFAULT_MACHINES)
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
    try:
        with open(os.path.expanduser("~/workspace/direct_chat/my_prompt_ids.txt"), "a") as f:
            f.write(pid + "\n")
    except OSError:
        pass
    deadline = t0 + 3600
    while time.time() < deadline:
        try:
            hist = http_json(f"http://{ip}:8188/history/{pid}", timeout=20)
        except Exception as e:  # transient poll failure: keep waiting
            log(f"poll error (retrying): {e}")
            time.sleep(10)
            continue
        entry = hist.get(pid) if isinstance(hist, dict) else None
        if entry:
            st = entry.get("status", {})
            if st.get("completed"):
                if st.get("status_str") != "success":
                    fail(f"job status {st.get('status_str')}",
                         machine=machine, prompt_id=pid)
                try:
                    vid = select_output(entry, "20", ("videos", "gifs", "images"))
                except SpecError as e:
                    fail(str(e), machine=machine, prompt_id=pid)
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
                    blob = read_limited(r)
                dest = safe_join(out_dir, filename)
                atomic_write(dest, blob)
                size = os.path.getsize(dest)
                if size != len(blob):
                    fail(f"size mismatch fetched {len(blob)} vs disk {size}",
                         machine=machine, prompt_id=pid)
                try:
                    _probe = subprocess.run(
                        ["ffprobe", "-v", "error", "-show_entries",
                         "format=duration", "-of", "json", dest],
                        capture_output=True, text=True, timeout=60)
                    _dur = float(json.loads(_probe.stdout)["format"]["duration"])
                    if _probe.returncode != 0 or not (_dur > 0):
                        fail(f"output video failed ffprobe check (duration={_dur})",
                             machine=machine, prompt_id=pid)
                except SystemExit:
                    raise
                except FileNotFoundError:
                    log("ffprobe not available; skipping video validity check")
                except Exception as e:
                    fail(f"output video failed ffprobe check: {e}",
                         machine=machine, prompt_id=pid)
                stem = os.path.splitext(filename)[0]
                frame_paths, sheet = extract_frames(dest, out_dir, stem)
                result = {"ok": True, "file": dest, "bytes": size, "frame_sheet": sheet,
                          "machine": machine, "prompt_id": pid,
                          "duration_s": round(time.time() - t0, 1),
                          "seed": spec["seed"], "frames": frames, "fps": FPS}
                if spec.get("last_frame_out"):
                    lf = os.path.abspath(os.path.expanduser(spec["last_frame_out"]))
                    if os.path.islink(lf):
                        fail(f"refusing to write last_frame_out through symlink: {lf}",
                             machine=machine, prompt_id=pid)
                    _parent = os.path.dirname(lf)
                    os.makedirs(_parent, exist_ok=True)
                    _tmp_lf = os.path.join(_parent, f".{os.path.basename(lf)}.tmp-{uuid.uuid4().hex}.png")
                    try:
                        subprocess.run(["ffmpeg", "-y", "-v", "error", "-sseof", "-0.1",
                                        "-i", dest, "-frames:v", "1", _tmp_lf],
                                       check=True, timeout=120)
                        with open(_tmp_lf, "rb") as _f:
                            os.fsync(_f.fileno())
                        os.replace(_tmp_lf, lf)
                        fsync_dir(_parent)
                    finally:
                        if os.path.exists(_tmp_lf):
                            os.unlink(_tmp_lf)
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

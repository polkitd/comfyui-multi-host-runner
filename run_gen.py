#!/usr/bin/env python3
"""Parameterized ComfyUI still-image runner.

Usage: python3 run_gen.py <spec.json>

Spec fields:
  route    "flux2_t2i" | "flux2_ref" | "qwen2511_edit"
  prompt   str
  seed     int
  prefix   str  (SaveImage filename_prefix)
  refs     [paths]  (flux2_ref: 1-2 images; qwen2511_edit: 1 image)
  width/height  optional (default 1024x1536; edits default to ref size)
  machine  "auto" (default, least-loaded) | "spark1" | "spark2" | "a6000_1" | "a6000_2"
  steps    optional override
  guidance optional (flux2, default 4.0)
  cfg      optional (qwen2511, default 4.0)
  out_dir  optional (default ~/workspace/comfyui)

Prints ONE JSON line on stdout: {ok, file, bytes, machine, prompt_id,
duration_s, seed, route} or {ok:false, error}. Progress goes to stderr.
"""
import json, math, os, re, sys, time, urllib.request, urllib.parse, uuid

DEFAULT_MACHINES = {"spark1": "192.0.2.20", "spark2": "192.0.2.21",
            "a6000_1": "192.0.2.8", "a6000_2": "192.0.2.55"}
MACHINES = dict(DEFAULT_MACHINES)  # replaced by load_machines() in main()
TIE_ORDER = ["spark1", "spark2", "a6000_2", "a6000_1"]  # measured speed, fastest first
PROXY = "http://proxy.example:3130"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": PROXY}))

BANNED = (r'\bpins?\b', r'\bneedles?\b', r'\bspikes?\b', r'\bwrapp?(ed|ing|s)?\b')


PREFIX_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
SAFE_FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
REF_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
ROUTES = {"flux2_t2i", "flux2_ref", "qwen2511_edit"}
REF_COUNTS = {"flux2_t2i": (0, 0), "flux2_ref": (1, 2), "qwen2511_edit": (1, 2)}

class SpecError(ValueError):
    pass

def fail(msg, **extra):
    """All failures: exactly one JSON line on stdout, nonzero exit."""
    print(json.dumps({"ok": False, "error": str(msg), **extra}))
    sys.exit(1)

def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)

def validate_safe_filename(name, what="filename"):
    """Reject path traversal / header injection in server- or spec-supplied names."""
    if not isinstance(name, str) or not name or name in (".", ".."):
        raise SpecError(f"invalid {what}: {name!r}")
    if name != os.path.basename(name) or "/" in name or "\\" in name:
        raise SpecError(f"invalid {what} (path separators not allowed): {name!r}")
    if any(c in name for c in '\r\n"\x00') or ".." in name.split("."):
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
MAX_PIXELS = 16777216
MAX_BLOB_BYTES = 67108864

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
    route = spec.get("route")
    if route not in ROUTES:
        raise SpecError(f"route must be one of {sorted(ROUTES)}, got {route!r}")
    if not isinstance(spec.get("prompt"), str) or not spec["prompt"].strip():
        raise SpecError("prompt must be a non-empty string")
    if not _is_int(spec.get("seed")) or not (0 <= spec["seed"] <= 2**63 - 1):
        raise SpecError(f"seed must be an int in [0, 2**63), got {spec.get('seed')!r}")
    if not isinstance(spec.get("prefix"), str) or not PREFIX_RE.match(spec["prefix"]):
        raise SpecError(f"prefix must match {PREFIX_RE.pattern}, got {spec.get('prefix')!r}")
    refs = spec.get("refs", [])
    if not isinstance(refs, list) or not all(isinstance(r, str) for r in refs):
        raise SpecError("refs must be a list of path strings")
    lo, hi = REF_COUNTS[route]
    if not (lo <= len(refs) <= hi):
        raise SpecError(f"{route} requires {lo}-{hi} refs, got {len(refs)}")
    for r in refs:
        if os.path.splitext(r)[1].lower() not in REF_EXTS:
            raise SpecError(f"ref extension must be one of {sorted(REF_EXTS)}: {r!r}")
        if not os.path.isfile(r):
            raise SpecError(f"ref not found: {r!r}")
    machine = spec.get("machine", "auto")
    if machine != "auto" and machine not in MACHINES:
        raise SpecError(f"machine must be 'auto' or one of {sorted(MACHINES)}, got {machine!r}")
    for k in ("width", "height"):
        if k in spec and (not _is_int(spec[k]) or not (16 <= spec[k] <= 8192)):
            raise SpecError(f"{k} must be an int in [16, 8192], got {spec[k]!r}")
    if "steps" in spec and (not _is_int(spec["steps"]) or not (1 <= spec["steps"] <= 200)):
        raise SpecError(f"steps must be an int in [1, 200], got {spec['steps']!r}")
    for k in ("guidance", "cfg"):
        if k in spec and (isinstance(spec[k], bool) or not isinstance(spec[k], (int, float))
                          or not math.isfinite(spec[k]) or not (0 <= spec[k] <= 100)):
            raise SpecError(f"{k} must be a finite number in [0, 100], got {spec[k]!r}")
    if len(spec["prompt"]) > 20000:
        raise SpecError("prompt too long (>20000 chars)")
    if len(spec["prefix"]) > 100:
        raise SpecError("prefix too long (>100 chars)")
    _w, _h = spec.get("width", 1024), spec.get("height", 1536)
    if _is_int(_w) and _is_int(_h) and _w * _h > MAX_PIXELS:
        raise SpecError(f"width*height {_w*_h} exceeds limit {MAX_PIXELS}")
    if "out_dir" in spec and not isinstance(spec["out_dir"], str):
        raise SpecError("out_dir must be a string")
    return spec

def log(*a):
    print(*a, file=sys.stderr, flush=True)

def http_json(url, payload=None, timeout=30):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    with opener.open(req, timeout=timeout) as r:
        return json.load(r)

def pick_machine(want):
    if want and want != "auto":
        if want not in MACHINES:
            raise SpecError(f"unknown machine {want!r} (auto or {sorted(MACHINES)})")
        return want
    best, best_load = None, None
    for name in TIE_ORDER:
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
        raise RuntimeError("no machine reachable")
    return best

def upload_ref(ip, path, unique_name):
    validate_safe_filename(unique_name, "upload filename")  # multipart header safety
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
        name = json.load(r).get("name")
    return validate_safe_filename(name, "uploaded ref name")

def flux2_base(spec, w, h):
    return {
      "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux2_dev_fp8mixed.safetensors", "weight_dtype": "default"}},
      "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "mistral_3_small_flux2_bf16.safetensors", "type": "flux2", "device": "default"}},
      "11": {"class_type": "VAELoader", "inputs": {"vae_name": "full_encoder_small_decoder.safetensors"}},
      "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": spec["prompt"]}},
      "5": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
      "6": {"class_type": "Flux2Scheduler", "inputs": {"steps": spec.get("steps", 20), "width": w, "height": h}},
      "7": {"class_type": "RandomNoise", "inputs": {"noise_seed": spec["seed"]}},
      "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
      "9": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["4", 0]}},
      "10": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["7", 0], "guider": ["9", 0], "sampler": ["8", 0], "sigmas": ["6", 0], "latent_image": ["5", 0]}},
      "12": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["11", 0]}},
      "13": {"class_type": "SaveImage", "inputs": {"images": ["12", 0], "filename_prefix": spec["prefix"]}},
    }

def build_flux2_t2i(spec, ref_names):
    w, h = spec.get("width", 1024), spec.get("height", 1536)
    wf = flux2_base(spec, w, h)
    wf["4"] = {"class_type": "FluxGuidance", "inputs": {"conditioning": ["3", 0], "guidance": spec.get("guidance", 4.0)}}
    return wf

def build_flux2_ref(spec, ref_names):
    from PIL import Image
    w, h = spec.get("width"), spec.get("height")
    if not w or not h:
        with Image.open(spec["refs"][0]) as im:
            w, h = im.size
    wf = flux2_base(spec, w, h)
    cond = ["3", 0]
    nid = 14
    for name in ref_names:
        wf[str(nid)] = {"class_type": "LoadImage", "inputs": {"image": name}}
        wf[str(nid + 1)] = {"class_type": "VAEEncode", "inputs": {"pixels": [str(nid), 0], "vae": ["11", 0]}}
        wf[str(nid + 2)] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": cond, "latent": [str(nid + 1), 0]}}
        cond = [str(nid + 2), 0]
        nid += 3
    wf["4"] = {"class_type": "FluxGuidance", "inputs": {"conditioning": cond, "guidance": spec.get("guidance", 4.0)}}
    return wf

def build_qwen2511(spec, ref_names):
    enc = {"clip": ["2", 0], "image1": ["13", 0], "prompt": spec["prompt"], "vae": ["3", 0]}
    wf = {
      "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "qwen_image_edit_2511_fp8mixed.safetensors", "weight_dtype": "default"}},
      "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors", "device": "default", "type": "qwen_image"}},
      "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
      "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.1}},
      "5": {"class_type": "LoadImage", "inputs": {"image": ref_names[0]}},
      "6": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": enc},
      "13": {"class_type": "FluxKontextImageScale", "inputs": {"image": ["5", 0]}},
      "14": {"class_type": "CFGNorm", "inputs": {"model": ["4", 0], "strength": 1.0}},
      "7": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"clip": ["2", 0], "image1": ["13", 0], "prompt": "", "vae": ["3", 0]}},
      "15": {"class_type": "FluxKontextMultiReferenceLatentMethod", "inputs": {"conditioning": ["6", 0], "reference_latents_method": "index_timestep_zero"}},
      "16": {"class_type": "FluxKontextMultiReferenceLatentMethod", "inputs": {"conditioning": ["7", 0], "reference_latents_method": "index_timestep_zero"}},
      "8": {"class_type": "VAEEncode", "inputs": {"pixels": ["13", 0], "vae": ["3", 0]}},
      "9": {"class_type": "KSampler", "inputs": {"cfg": spec.get("cfg", 4.0), "denoise": 1.0, "latent_image": ["8", 0], "model": ["14", 0],
                                                "negative": ["16", 0], "positive": ["15", 0], "sampler_name": "euler",
                                                "scheduler": "simple", "seed": spec["seed"], "steps": spec.get("steps", 40)}},
      "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["3", 0]}},
      "11": {"class_type": "SaveImage", "inputs": {"filename_prefix": spec["prefix"], "images": ["10", 0]}},
    }
    if len(ref_names) > 1:
        wf["12"] = {"class_type": "LoadImage", "inputs": {"image": ref_names[1]}}
        enc["image2"] = ["12", 0]
    return wf

BUILDERS = {"flux2_t2i": build_flux2_t2i, "flux2_ref": build_flux2_ref, "qwen2511_edit": build_qwen2511}


def main():
    if len(sys.argv) != 2:
        fail("usage: run_gen.py <spec.json>")
    global MACHINES
    MACHINES = load_machines(DEFAULT_MACHINES)
    with open(sys.argv[1]) as f:
        spec = validate_spec(json.load(f))
    for pat in BANNED:
        if re.search(pat, spec["prompt"], re.I):
            fail(f"banned word {pat!r} in prompt")
    route = spec["route"]
    machine = pick_machine(spec.get("machine", "auto"))
    ip = MACHINES[machine]
    log(f"machine: {machine} ({ip})")
    ref_names = []
    for i, rp in enumerate(spec.get("refs", [])):
        ext = os.path.splitext(rp)[1].lower()
        # Unique per upload (uuid) + overwrite=false: parallel jobs with the
        # same prefix/seed can no longer clobber each other's reference.
        unique = f"{spec['prefix']}_ref{i}_{spec['seed']}_{uuid.uuid4().hex}{ext}"
        ref_names.append(upload_ref(ip, rp, unique))
        log(f"uploaded ref {i}: {ref_names[-1]}")
    wf = BUILDERS[route](spec, ref_names)
    t0 = time.time()
    resp = http_json(f"http://{ip}:8188/prompt", {"prompt": wf, "client_id": f"run_gen_{spec['seed']}_{uuid.uuid4().hex[:8]}"})
    pid = resp.get("prompt_id") if isinstance(resp, dict) else None
    if not pid:
        fail(f"submit failed: no prompt_id in response {resp!r}", machine=machine)
    log(f"submitted prompt_id={pid}")
    try:
        with open(os.path.expanduser("~/workspace/direct_chat/my_prompt_ids.txt"), "a") as f:
            f.write(pid + "\n")
    except OSError:
        pass
    deadline = t0 + 1800
    while time.time() < deadline:
        try:
            hist = http_json(f"http://{ip}:8188/history/{pid}", timeout=20)
        except Exception as e:  # transient poll failure: keep waiting
            log(f"poll error (retrying): {e}")
            time.sleep(5)
            continue
        entry = hist.get(pid) if isinstance(hist, dict) else None
        if entry:
            st = entry.get("status", {})
            if st.get("completed"):
                if st.get("status_str") != "success":
                    fail(f"job status {st.get('status_str')}", machine=machine, prompt_id=pid)
                save_node = "11" if route == "qwen2511_edit" else "13"
                try:
                    img = select_output(entry, save_node, ("images",))
                except SpecError as e:
                    fail(str(e), machine=machine, prompt_id=pid)
                filename = validate_safe_filename(img.get("filename"), "output filename")
                subfolder = img.get("subfolder", "")
                if subfolder and (".." in subfolder.split("/") or subfolder.startswith("/")):
                    fail(f"invalid output subfolder: {subfolder!r}", machine=machine, prompt_id=pid)
                if img.get("type", "output") not in ("output", "input", "temp"):
                    fail(f"invalid output type: {img.get('type')!r}", machine=machine, prompt_id=pid)
                q = urllib.parse.urlencode({"filename": filename,
                                            "subfolder": subfolder,
                                            "type": img.get("type", "output")})
                with opener.open(f"http://{ip}:8188/view?{q}", timeout=120) as r:
                    blob = read_limited(r)
                try:
                    import io
                    from PIL import Image
                    with Image.open(io.BytesIO(blob)) as _im:
                        _im.verify()
                    with Image.open(io.BytesIO(blob)) as _im:
                        _im.load()
                        if _im.width * _im.height > MAX_PIXELS:
                            fail(f"output image too large: {_im.width}x{_im.height}",
                                 machine=machine, prompt_id=pid)
                except SystemExit:
                    raise
                except Exception as e:
                    fail(f"output is not a decodable image: {e}",
                         machine=machine, prompt_id=pid)
                out_dir = os.path.expanduser(spec.get("out_dir", "~/workspace/comfyui"))
                os.makedirs(out_dir, exist_ok=True)
                dest = safe_join(out_dir, filename)
                atomic_write(dest, blob)
                size = os.path.getsize(dest)
                if size != len(blob):
                    fail(f"size mismatch fetched {len(blob)} vs disk {size}",
                         machine=machine, prompt_id=pid)
                print(json.dumps({"ok": True, "file": dest, "bytes": size, "machine": machine,
                                  "prompt_id": pid, "duration_s": round(time.time() - t0, 1),
                                  "seed": spec["seed"], "route": route}))
                return
        time.sleep(5)
    fail("timeout waiting for completion", machine=machine, prompt_id=pid)

if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        fail(f"{type(e).__name__}: {e}")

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
  machine  "auto" (default, least-loaded) | a key from machines.json
  steps    optional override
  guidance optional (flux2, default 4.0)
  cfg      optional (qwen2511, default 4.0)
  out_dir  optional (default ~/workspace/comfyui)

Prints ONE JSON line on stdout: {ok, file, bytes, machine, prompt_id,
duration_s, seed, route} or {ok:false, error}. Progress goes to stderr.
"""
import json, os, re, sys, time, urllib.request, urllib.parse, uuid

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
TIE_ORDER = list(MACHINES)  # config order = dispatch preference

BANNED = (r'\bpins?\b', r'\bneedles?\b', r'\bspikes?\b', r'\bwrapp?(ed|ing|s)?\b')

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
    boundary = uuid.uuid4().hex
    with open(path, "rb") as f:
        blob = f.read()
    body = b""
    body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{unique_name}\"\r\nContent-Type: image/png\r\n\r\n".encode()
    body += blob + b"\r\n"
    body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n".encode()
    body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"type\"\r\n\r\ninput\r\n".encode()
    body += f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(f"http://{ip}:8188/upload/image", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with opener.open(req, timeout=60) as r:
        return json.load(r)["name"]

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
    spec = json.load(open(sys.argv[1]))
    for pat in BANNED:
        if re.search(pat, spec["prompt"], re.I):
            print(json.dumps({"ok": False, "error": f"banned word {pat!r} in prompt"}))
            return
    route = spec["route"]
    machine = pick_machine(spec.get("machine", "auto"))
    ip = MACHINES[machine]
    log(f"machine: {machine} ({ip})")
    ref_names = []
    for i, rp in enumerate(spec.get("refs", [])):
        ext = os.path.splitext(rp)[1] or ".png"
        ref_names.append(upload_ref(ip, rp, f"{spec['prefix']}_ref{i}_{spec['seed']}{ext}"))
        log(f"uploaded ref {i}: {ref_names[-1]}")
    wf = BUILDERS[route](spec, ref_names)
    t0 = time.time()
    resp = http_json(f"http://{ip}:8188/prompt", {"prompt": wf, "client_id": f"run_gen_{spec['seed']}"})
    pid = resp["prompt_id"]
    log(f"submitted prompt_id={pid}")
    deadline = t0 + 1800
    while time.time() < deadline:
        hist = http_json(f"http://{ip}:8188/history/{pid}", timeout=20)
        entry = hist.get(pid)
        if entry:
            st = entry.get("status", {})
            if st.get("completed"):
                if st.get("status_str") != "success":
                    print(json.dumps({"ok": False, "error": f"job status {st.get('status_str')}",
                                      "machine": machine, "prompt_id": pid}))
                    return
                outs = []
                for node_out in entry.get("outputs", {}).values():
                    outs += node_out.get("images", [])
                if not outs:
                    print(json.dumps({"ok": False, "error": "no image outputs",
                                      "machine": machine, "prompt_id": pid}))
                    return
                img = outs[0]
                q = urllib.parse.urlencode({"filename": img["filename"],
                                            "subfolder": img.get("subfolder", ""),
                                            "type": img.get("type", "output")})
                with opener.open(f"http://{ip}:8188/view?{q}", timeout=120) as r:
                    blob = r.read()
                out_dir = os.path.expanduser(spec.get("out_dir", "~/workspace/comfyui"))
                os.makedirs(out_dir, exist_ok=True)
                dest = os.path.join(out_dir, img["filename"])
                with open(dest, "wb") as f:
                    f.write(blob)
                size = os.path.getsize(dest)
                if size != len(blob):
                    print(json.dumps({"ok": False, "error": f"size mismatch fetched {len(blob)} vs disk {size}",
                                      "machine": machine, "prompt_id": pid}))
                    return
                print(json.dumps({"ok": True, "file": dest, "bytes": size, "machine": machine,
                                  "prompt_id": pid, "duration_s": round(time.time() - t0, 1),
                                  "seed": spec["seed"], "route": route}))
                return
        time.sleep(5)
    print(json.dumps({"ok": False, "error": "timeout waiting for completion",
                      "machine": machine, "prompt_id": pid}))

if __name__ == "__main__":
    main()

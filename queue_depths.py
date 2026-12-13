#!/usr/bin/env python3
"""Print ComfyUI queue depths for every configured machine; recommend the least-loaded.

Usage: python3 queue_depths.py
Machines come from $COMFYUI_MACHINES (JSON object) or machines.json beside
this file. $COMFYUI_PROXY optionally routes requests through an HTTP proxy.
"""
import json, os, urllib.request

def load_machines():
    env = os.environ.get("COMFYUI_MACHINES")
    if env:
        return json.loads(env)
    cfg = os.path.join(os.path.dirname(os.path.abspath(__file__)), "machines.json")
    if os.path.exists(cfg):
        return json.load(open(cfg))
    return {"host1": "192.0.2.10", "host2": "192.0.2.11"}

PROXY = os.environ.get("COMFYUI_PROXY", "")
opener = urllib.request.build_opener(
    urllib.request.ProxyHandler({"http": PROXY} if PROXY else {}))

def depth(ip):
    with opener.open(f"http://{ip}:8188/queue", timeout=15) as r:
        d = json.load(r)
    return len(d.get("queue_running", [])), len(d.get("queue_pending", []))

results = []
for name, ip in load_machines().items():
    try:
        run, pend = depth(ip)
        results.append((run + pend, pend, name, ip, run))
        print(f"{name} ({ip}): running {run} / pending {pend}")
    except Exception as e:
        print(f"{name} ({ip}): no response ({e})")

if results:
    results.sort()
    _, _, name, ip, _ = results[0]
    print(f"recommended: {name} ({ip}) — least loaded")

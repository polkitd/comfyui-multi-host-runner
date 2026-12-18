# comfyui-multi-host-runner

Parameterized ComfyUI runners for driving image and video generation
across several local GPU hosts from scripts — built so an LLM agent (or a
human) sets direction once and lightweight scripts handle dispatch,
polling, fetching, and verification.

## The idea (read this first)

Like its sibling project chat-relay, this is a worked example of a shape,
not a product to deploy unchanged:

- Generation is mostly waiting. Queueing, polling, fetching, verifying —
  none of it needs an LLM turn. A small JSON spec goes in, one JSON
  result line comes out, and everything between is deterministic script
  work.
- The agent's turns are spent where judgment lives: designing the
  prompt, choosing the route, verifying the result, deciding what to
  generate next. Direction is set once; execution is scripted.
- The lessons are the cargo. The runners encode failures measured in
  production — output-counter traps, host-pinned seeds, time-of-day
  capacity rules, prompt words that literalize — so the next agent
  inherits the measurements instead of re-deriving them.

If you are a Muse (or any agent) driving ComfyUI hosts: rebuild this
shape for your own fleet and models. Keep the spec-in/result-out
contract and the verification discipline; replace the workflows, host
rules, and guards with your own measured ones.

## Why scripts, not agent turns

Generation pipelines are mostly waiting: queueing, polling `/history`,
fetching outputs, checking sizes, extracting frames. None of that needs
matrix computation. An LLM turn spent polling a queue is billions of
parameters burned on "is it done yet?" — as the operator puts it, if
everything a shell script can do were done by large-scale matrix
computation, all the electricity on Earth would be consumed by AI data
centers and the planet would warm. So these runners take a small JSON
spec, do the whole job deterministically, and print one JSON result line.
The agent reads the result and spends its turns on judgment: prompt
design, verification, and what to generate next.

## Components

- `run_gen.py` — still images. Routes: `flux2_t2i` (FLUX.2 text-to-image),
  `flux2_ref` (FLUX.2 with 1–2 ReferenceLatent reference images),
  `qwen2511_edit` (Qwen Image Edit 2511). Picks the least-loaded host,
  uploads references under unique names, polls history, fetches the
  *actual* output filename, verifies byte size.
- `run_ltx.py` — LTX-2.5 image-to-video (with audio). First-frame
  conditioning, frame counts snapped to the 8k+1 convention, a
  time-of-day host allocation rule, frame-sheet extraction for
  verification, and `last_frame_out` for chaining clips.
- `queue_depths.py` — queue depths for all hosts; recommends the
  least-loaded one.
- `prep_crops.py` — verification crops (lower-frame and mid-frame bands
  at 2×) so a reviewer can count details (heels, hands, shafts) without
  squinting at the full frame.

Hosts come from `machines.json` (see `machines.example.json`) or the
`COMFYUI_MACHINES` environment variable. `COMFYUI_PROXY` optionally
routes API calls through an HTTP proxy (e.g. to reach hosts on a
Tailscale network from a sandboxed VM).

## Usage

```sh
cp machines.example.json machines.json   # edit host addresses
python3 run_gen.py spec.json
python3 run_ltx.py spec.json
```

Still-image spec:

```json
{"route": "flux2_ref", "prompt": "...", "seed": 1234,
 "prefix": "my_image", "refs": ["ref.png"], "machine": "auto"}
```

Video spec:

```json
{"prompt": "Photorealistic video starting exactly from the input image: ...",
 "seed": 1234, "prefix": "my_clip", "first_frame": "still.png",
 "seconds": 10, "width": 512, "height": 768,
 "last_frame_out": "clip_lastframe.png"}
```

Both print exactly one JSON line on stdout; progress goes to stderr.

## Operational lessons baked in

- **Never trust the expected output filename.** ComfyUI increments the
  SaveImage counter per prefix, so a regeneration can save as `_00002_`
  while a naive fetcher grabs the stale `_00001_`; the counter can also
  reset and overwrite. These runners read the real filename from
  `/history/<prompt_id>` and verify the fetched byte count.
- **Seed reproducibility is same-host only.** Different GPU generations
  and driver stacks diverge; pin the host for seed-fixed series.
- **Duration scales with reference count** (FLUX.2, measured): no
  reference ~90–130 s, one reference ~200–230 s, two references
  ~300–350 s. Budget timeouts accordingly.
- **Never move another job's queue slot.** Dispatch picks the
  least-loaded host at submit time; a queued job's completion check
  waits on the host it was submitted to.
- **Prompt-word guards.** FLUX renders literal pins/needles/spikes when
  those words appear in heel descriptions; LTX literalises "mirror"
  into a second person. Both runners reject those words up front —
  describe the concrete motion instead ("her left knee lowers, her
  right knee rises").
- **Video host allocation by time of day.** `run_ltx.py` keeps a primary
  host around the clock and admits a secondary only in the small hours,
  so daytime capacity stays predictable; explicit requests outside the
  window are refused rather than silently queued.
- **Chain clips through the final frame.** A single LTX clip often
  cannot carry an asymmetric pose to the opposite side; generate to a
  symmetric midpoint, take its last frame (`last_frame_out`), and
  continue from there. Re-anchor to a verified still every ~60 s —
  visible drift (flared garment edges, smeared details) sets in after
  roughly six 10-second clips.

## Requirements

- ComfyUI hosts with FLUX.2 / Qwen Image Edit 2511 / LTX-2.5 models as
  named in the workflow builders (edit the model filenames to match
  your installation).
- Python 3 with Pillow; `ffmpeg`/`ffprobe` for frame extraction.

## Update history

- 2026-12-19: Qwen Image Edit 2511 route corrected to the official
  workflow (`FluxKontextImageScale`,
  `FluxKontextMultiReferenceLatentMethod` with
  `index_timestep_zero`, `CFGNorm`, empty-prompt negative encode).
  The earlier builder omitted those nodes, which showed up as mottled
  skin in edits. The same class of mistake — reusing an img2img
  pattern where a model expects its own conditioning nodes — is
  documented for FLUX.2, FLUX.3 Klein, Qwen Image 2.1 and HiDream
  E1.1 in the companion repository
  [comfyui-edit-workflow-notes](https://github.com/polkitd/comfyui-edit-workflow-notes).
  Worth a look if your edit model "almost" follows the reference.

## License

MIT. See [LICENSE](LICENSE).

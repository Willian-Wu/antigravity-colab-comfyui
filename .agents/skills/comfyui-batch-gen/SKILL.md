---
name: comfyui-batch-gen
description: >-
  Use this skill when the user wants AI-agent automated image generation or
  large-batch unattended image generation (自动出图 / 批量出图 / 无人值守出图 /
  batch text-to-image / Style Reference batch) against a ComfyUI server
  (Google Colab L4/A100 over cloudflared/proxy or local ComfyUI). Handles prompt
  expansion into a structured JSON manifest, zero-GPU pre-flight validation,
  resumable queued API execution with retries, local image download, and
  automatic HTML gallery generation.
---

# ComfyUI Automated & Unattended Batch Image Generation

End-to-end workflow for turning high-level creative briefs, CSV/Markdown lists, or style-transfer tasks into unattended, resumable batch image generation jobs via the ComfyUI HTTP API (with native out-of-the-box support for **Krea 2 Turbo / RAW**, **Krea 2 Style Reference**, and arbitrary exported **ComfyUI API workflows**).

All execution is handled by the zero-dependency Python 3 runner: [scripts/comfy_batch.py](./scripts/comfy_batch.py) (resolve relative to this `SKILL.md` — e.g. `.agents/skills/comfyui-batch-gen/scripts/comfy_batch.py` inside this repo, or `~/.gemini/config/skills/comfyui-batch-gen/scripts/comfy_batch.py` when installed globally).

> Related skills in this repo: for **Character LoRA special training (角色特训 / 补盲 / 盯盘)** use `krea2-lora-train`; for **Wan 2.2 14B FP8 Image-to-Video (图生视频)** use `wan22-i2v`.

## Hard Rules

1. **Pre-flight before burning GPU**: Always run `validate` (`--dry-run`) before launching `run`. For batches of **10+ images**, present the prompt count, estimated runtime, and estimated Colab Compute Unit (CU) cost and get user confirmation first.
2. **Never poll in a sleep loop**: Launch `comfy_batch.py run` as a single command (backgrounded if long, with `NotificationTimeoutSeconds`), and wait for reactive completion notification rather than writing shell `sleep` polling loops.
3. **Never lose progress on disconnect**: Keep `--skip-existing` enabled (default). If a Colab tunnel drops mid-batch, ask the user for the new tunnel URL and re-run the exact same command — completed items in `results.jsonl` / `images/` are skipped automatically.
4. **Always remind about idle GPU cost**: After a batch finishes (or fails permanently), remind the user to disconnect the Colab runtime (`L4 ≈ 1.71 CU/h`, `A100 ≈ 8.71 CU/h`) so idle GPUs do not burn Compute Units. Do **not** recommend standard 12.7 GB-RAM Colab T4 for Krea 2 FP8 (`13.1 GB` model > `12.7 GB` RAM → OOM crash).
5. **No leaked tunnel URLs or tokens**: Never commit live `trycloudflare.com` URLs, OAuth tokens, or API keys into Git repositories.

---

## Step 1: Locate & Probe the ComfyUI Server

1. Obtain the ComfyUI server base URL from the user (e.g., `https://xxxx.trycloudflare.com` from Colab Cell 5, or `http://127.0.0.1:8188` locally; strip any trailing `#fragment`).
   - If the user already has ComfyUI open in Chrome and asks you to find it, inspect open tabs via Chrome DevTools (`list_pages`) to get the active `trycloudflare.com` / `localhost:8188` URL.
2. Probe the server to verify connectivity, GPU VRAM, queue status, and available Krea-2 / custom checkpoints & LoRAs:
   ```bash
   python3 .agents/skills/comfyui-batch-gen/scripts/comfy_batch.py probe \
     --server "<COMFY_URL>"
   ```
3. If `probe` fails (e.g., HTTP 530), guide the user to verify Colab Cell 5 is running (or switch `TUNNEL_MODE` between `cloudflared` and `colab_proxy`).
   - **Headless `colab exec` note**: When launching ComfyUI headlessly via `colab exec` instead of Colab Web UI Cell 5, keep the ComfyUI launcher running in the foreground of `colab exec -s <name> --timeout 0` (backgrounded locally) rather than detaching it with `nohup` and exiting `colab exec` — otherwise Colab sees the Jupyter kernel as `IDLE` and may reclaim the VM after ~30 minutes mid-batch.

---

## Step 2: Author the Batch Manifest (`prompts.json`)

Create a dedicated output/job directory inside the user's workspace (e.g., `./batch_jobs/<job_name>/`) and write `prompts.json`.

- Reference examples: [examples/prompts.example.json](./examples/prompts.example.json) (T2I + LoRA + variants) and [examples/dark_fairytale_20.json](./examples/dark_fairytale_20.json) (full 20-card Style Reference deck)
- Full field schema & custom API workflow syntax: [references/architecture-and-tips.md](./references/architecture-and-tips.md)

### Prompt Authoring Best Practices
- **Expand brief ideas into rich English visual prompts** (subject, pose/action, costume/material details, framing/camera angle, environment, lighting/atmosphere, rendering style) unless the user specifically requires verbatim prompts or rendered Chinese/English text.
- **Set `prompt_enhance: false`** when you (the Agent) already wrote detailed prompts — this saves VRAM and several seconds per image and prevents drift. Set `prompt_enhance: true` only for short 1-line user keywords.
- **Use `defaults`** at top level to lock shared resolution (`width`, `height`), `workflow` (`krea2_turbo_t2i` or `krea2_style_reference`), `unet_name: "auto"`, `clip_name: "auto"`, `steps` (`8` for Turbo, `52` for RAW), `cfg` (`1.0` for Turbo, `3.5` for RAW), optional `lora_name` / `lora_strength` (`0.85` recommended for Style Reference daylight/clean shots, `0.78` for outfit decoupling, `0.85` for pure-T2I character LoRAs), `lora_trigger`, and optional shared `style_images`.
- **Prevent trigger-word sign leaks**: When using a character LoRA `lora_trigger` in urban/neon scenes, include `no text, no readable signs, no logos` so Krea 2 does not print the trigger token onto street signs.
- **Use `variants: N`** on an item when the user wants multiple seed explorations of the same concept (auto-expands to `<slug>_v1`..`<slug>_vN`).
- **Keep `slug` filesystem-safe** (`[a-zA-Z0-9_-]+`, unique per item).

---

## Step 3: Validate & Estimate Cost (Checkpoint)

Run zero-GPU pre-flight validation against the manifest (and optionally check model existence on the live server):

```bash
python3 .agents/skills/comfyui-batch-gen/scripts/comfy_batch.py validate \
  --manifest "<JOB_DIR>/prompts.json" \
  --server "<COMFY_URL>"
```

Verify:
- Zero schema errors, zero duplicate slugs, all local `style_images` paths exist, and requested `unet_name` / `clip_name` / `vae_name` / `lora_name` are present on the server.
- For **10+ images**, summarize total image count, estimated duration, and estimated Colab CU cost for the user and wait for confirmation before starting `run`.

---

## Step 4: Execute Unattended Batch Run

Run the resumable batch job:

```bash
python3 .agents/skills/comfyui-batch-gen/scripts/comfy_batch.py run \
  --server "<COMFY_URL>" \
  --manifest "<JOB_DIR>/prompts.json" \
  --out "<JOB_DIR>/out" \
  --dashboard \
  --dashboard-port 8765 \
  --retries 2 \
  --timeout 600 \
  --json-summary
```

Key behaviors built into `comfy_batch.py run`:
- **Live two-column progress dashboard (`--dashboard`)**: Starts a local zero-dependency dashboard via [scripts/batch_dashboard.py](./scripts/batch_dashboard.py) on `http://127.0.0.1:8765` (left column: progress bar, KPIs, ETA, auto-updating thumbnail grid; right column: sticky live `<out>/run.log`). Add `--dashboard-open` or `--dashboard-open-app "Microsoft Edge"` to auto-open on start, or inspect any existing run standalone via `comfy_batch.py dashboard --manifest ... --out ...`.
- **Auto-detects L4 FP8 vs A100 BF16** when `unet_name`/`clip_name` is `"auto"`.
- **Deduplicates reference image uploads** (`/upload/image`) by SHA-256 so shared `style_images` upload only once per run.
- **Resumable ledger**: Writes every completed/failed item to `<JOB_DIR>/out/results.jsonl`, downloads PNGs to `<JOB_DIR>/out/images/<slug>.png`, and updates `<JOB_DIR>/out/gallery.html` incrementally after each image.
- **Circuit breaker**: Aborts cleanly after `--max-consecutive-errors` (default `3`) consecutive server/tunnel failures so a disconnected Colab never hangs indefinitely.
- **Resuming after disconnect**: Re-run the exact same command with the new `--server` URL; already generated images are skipped automatically.

---

## Step 5: Verify, Deliver Gallery & Shutdown Reminder

1. Inspect the final JSON summary printed by `comfy_batch.py run` (and spot-check generated PNGs with `read_file` to verify visual quality / prompt adherence).
2. Report to the user with clickable file links:
   - Total succeeded / skipped / failed count and average seconds per image
   - Output directory (`<JOB_DIR>/out/images/`)
   - Visual contact sheet (`<JOB_DIR>/out/gallery.html`)
   - If any items failed, show the exact resume/retry command
3. **Remind the user to disconnect their Colab GPU runtime** once they are done generating to avoid idle CU charges.

---

## Optional: Fully Headless Cloud Auto-Boot / Auto-Shutdown

See [references/architecture-and-tips.md](./references/architecture-and-tips.md#5-headless-colab-ultra-integration-optional).

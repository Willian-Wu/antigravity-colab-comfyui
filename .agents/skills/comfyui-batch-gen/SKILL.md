---
name: comfyui-batch-gen
description: >-
  Use this skill when the user wants AI-agent automated image generation,
  large-batch unattended image generation (自动出图 / 批量出图 / 无人值守出图 /
  batch text-to-image / Style Reference batch), Krea 2 Character LoRA special
  training (角色特训 / 角色 LoRA 微调 / 补盲数据集 / 挑图上传 Drive / 训练盯盘监控 /
  选步数发布), Colab L4 background model prefetching, or Wan 2.2 14B FP8
  Image-to-Video (图生视频 / 动态卡) against a ComfyUI server (Google Colab
  L4/A100 over cloudflared/proxy or local ComfyUI). Handles prompt expansion,
  zero-GPU validation, resumable API batching, visual quality triage, Drive
  upload & scheduled training supervision, and MP4 video generation.
---

# ComfyUI Automated Batch Gen, Krea 2 Character LoRA Special Training & Wan 2.2 I2V

End-to-end agent workflow for **Google Colab L4 / A100 + ComfyUI + Krea 2 + Wan 2.2**:
- **Workflow A (Batch Image Generation)**: Unattended, resumable text-to-image, Style Reference, and custom ComfyUI API workflows via [scripts/comfy_batch.py](./scripts/comfy_batch.py).
- **Workflow B (Character LoRA Special Training / 角色特训 & Wan 2.2 I2V)**: Full IP creation loop — 8-shot decoupling dataset expansion + zero-VRAM model prefetching ([scripts/prefetch_l4_models.py](./scripts/prefetch_l4_models.py)) → strict visual triage & Google Drive upload → `krea2_lora_train_colab.ipynb` training with Drive-based scheduled supervision & early-stop selection → pure-T2I LoRA cross-world showcase → **Wan 2.2 14B FP8 + LightX2V 4-step I2V** ([scripts/run_wan22_i2v.py](./scripts/run_wan22_i2v.py)).

Resolve all relative script paths from this `SKILL.md` directory (e.g., `.agents/skills/comfyui-batch-gen/scripts/...` inside the repo, or `~/.gemini/config/skills/comfyui-batch-gen/scripts/...` when installed globally).

## Hard Rules

1. **Pre-flight before burning GPU**: Always run `validate` (`--dry-run`) before launching `run`. For batches of **10+ images**, present the prompt count, estimated runtime, and estimated Colab Compute Unit (CU) cost and get user confirmation first.
2. **Never poll in a sleep loop**: Launch `comfy_batch.py run` or `run_wan22_i2v.py` as a single command (backgrounded if long, with `NotificationTimeoutSeconds`), and wait for reactive completion notification rather than writing shell `sleep` polling loops. For multi-hour LoRA training supervision, use the `schedule` tool (`*/25 * * * *`) instead of shell loops.
3. **Never lose progress on disconnect**: Keep `--skip-existing` enabled (default). If a Colab tunnel drops mid-batch, ask the user for the new tunnel URL and re-run the exact same command — completed items in `results.jsonl` / `images/` are skipped automatically.
4. **Single-L4 discipline & idle GPU reminders**: Never leave both the inference notebook and LoRA training notebook running on L4 simultaneously (double CU burn). After any job finishes (or fails permanently), remind the user to disconnect the Colab runtime (`L4 ≈ 1.71 CU/h`, `A100 ≈ 8.71 CU/h`). Do **not** recommend standard 12.7 GB-RAM Colab T4 for Krea 2 FP8 or Wan 2.2 14B (guaranteed RAM OOM).
5. **No leaked tunnel URLs, personal IDs, or tokens**: Never commit live `trycloudflare.com` URLs, personal Drive IDs/emails, OAuth tokens, or API keys into Git repositories.

---

## Workflow A: Automated & Unattended Batch Image Generation

### Step 1: Locate & Probe the ComfyUI Server
1. Obtain the ComfyUI server base URL from the user (e.g., `https://xxxx.trycloudflare.com` from Colab Cell 5, or `http://127.0.0.1:8188` locally; strip any trailing `#fragment`).
   - If the user asks you to find an already-open ComfyUI tab in Chrome, inspect open tabs via Chrome DevTools (`list_pages`).
2. Probe the server to verify connectivity, GPU VRAM, queue status, and installed checkpoints/LoRAs:
   ```bash
   python3 .agents/skills/comfyui-batch-gen/scripts/comfy_batch.py probe \
     --server "<COMFY_URL>"
   ```
3. If `probe` fails (e.g., HTTP 530), guide the user to verify Colab Cell 5 is running (or switch `TUNNEL_MODE` between `cloudflared` and `colab_proxy`).

### Step 2: Author the Batch Manifest (`prompts.json`)
Create a dedicated job directory inside the user's workspace (e.g., `./batch_jobs/<job_name>/`) and write `prompts.json`.
- Reference examples: [examples/prompts.example.json](./examples/prompts.example.json), [examples/dark_fairytale_20.json](./examples/dark_fairytale_20.json), [examples/lora_coverage_8.json](./examples/lora_coverage_8.json), [examples/lora_showcase_6.json](./examples/lora_showcase_6.json)
- Full field schema & custom API workflow syntax: [references/architecture-and-tips.md](./references/architecture-and-tips.md)

**Prompt authoring best practices**:
- Expand brief ideas into rich English visual prompts (subject, pose/action, costume/material, framing/angle, environment, lighting, rendering style) unless verbatim text is required.
- Set `prompt_enhance: false` when you already wrote detailed prompts (saves VRAM & time and prevents drift).
- Use `defaults` to lock `width`, `height`, `workflow` (`krea2_turbo_t2i` or `krea2_style_reference`), `unet_name: "auto"`, `clip_name: "auto"`, `steps` (`8` Turbo / `52` RAW), `cfg` (`1.0` Turbo / `3.5` RAW), `lora_name` / `lora_strength` (`0.85` for Style Reference daylight/clean shots, `0.78` for outfit-decoupling shots, `0.85` for pure-T2I character LoRAs), and `lora_trigger`.
- Add `no text, no readable signs, no logos` on urban/neon scenes when using a character LoRA trigger word so Krea 2 does not print the trigger token on signs.

### Step 3: Validate & Estimate Cost (Checkpoint)
```bash
python3 .agents/skills/comfyui-batch-gen/scripts/comfy_batch.py validate \
  --manifest "<JOB_DIR>/prompts.json" \
  --server "<COMFY_URL>"
```
Verify zero schema/duplicate errors, all local `style_images` exist, and requested models/LoRAs exist on the live server. For **10+ images**, summarize image count, estimated duration, and estimated CU cost and get confirmation first.

### Step 4: Execute Unattended Batch Run
```bash
python3 .agents/skills/comfyui-batch-gen/scripts/comfy_batch.py run \
  --server "<COMFY_URL>" \
  --manifest "<JOB_DIR>/prompts.json" \
  --out "<JOB_DIR>/out" \
  --retries 2 \
  --timeout 600 \
  --json-summary
```
Built-in guarantees: auto L4 FP8 / A100 BF16 selection, SHA-256 reference image upload deduplication, resumable `results.jsonl` ledger, live-updating `gallery.html`, and 3-error circuit breaker.

### Step 5: Verify, Deliver Gallery & Shutdown Reminder
1. Inspect the JSON summary and visually spot-check generated PNGs with `read_file`.
2. Report succeeded/skipped/failed counts, avg seconds/image, clickable links to `<JOB_DIR>/out/images/` and `<JOB_DIR>/out/gallery.html`, and resume command if any item failed.
3. Remind the user to disconnect their Colab GPU runtime when idle.

---

## Workflow B: Character LoRA Special Training (角色特训) & Wan 2.2 I2V

Use this 4-stage pipeline whenever the user wants to lock a fixed character into a reusable **Krea 2 LoRA** and/or animate hero shots into **Wan 2.2 14B FP8 videos**. Read the complete benchmarks, caption checks, and gotchas in [references/character-lora-training.md](./references/character-lora-training.md) before running.

1. **Stage 1 — Parallel Dataset Expansion & Zero-VRAM Model Prefetch**:
   - While ComfyUI is warm, run an **8-shot LoRA coverage & decoupling pack** ([examples/lora_coverage_8.json](./examples/lora_coverage_8.json): 2 close-ups, 2 daylight full-body, 2 bright expression/indoor, 2 casual outfit-decoupling shots at `lora_strength: 0.78`) so the dataset reaches ~40% decoupled / ~60% signature shots.
   - Simultaneously give the user [scripts/prefetch_l4_models.py](./scripts/prefetch_l4_models.py) to run in Colab Terminal (`nohup python3 /content/prefetch_l4_models.py --groups upscale,lora,i2v > /content/prefetch.log 2>&1 &`) — zero VRAM usage, pulls `4x-UltraSharp`, `krea2_raw_bf16.safetensors` (26.28 GB), and Wan 2.2 14B FP8 + LightX2V 4-step weights (~38.03 GB) atomically into Drive while GPU renders.
2. **Stage 2 — Strict Visual Triage & Google Drive Upload**:
   - Inspect **every** candidate PNG with `read_file`; exclude hairline/bangs drift, age/proportion drift, or broken hands to curate **15–18 clean images**.
   - If the `gdrive` plugin is connected, inspect `MyDrive/ComfyUI_Krea2/datasets/` first (match any folder already initialized by Colab Cell 2) and upload via `gdrive mutate upload`, verifying final remote count.
3. **Stage 3 — Colab LoRA Training & Scheduled Drive Supervision (盯盘)**:
   - Remind the user to **disconnect the ComfyUI L4** before starting `krea2_lora_train_colab.ipynb`.
   - Remind them to set `CHARACTER_CLASS` accurately (e.g., `"anime girl"` for 2D/painterly characters instead of `"young woman"`), verify `.txt` captions on Drive do not leak hair/eye color, and keep `PUBLISH_FILENAME` in Cell 8 blank or a bare filename (never a directory path).
   - If asked to monitor training, set a `schedule` cron (`*/25 * * * *`, `MaxIterations: 20`) to inspect `MyDrive/ComfyUI_Krea2/train_output/<JOB_NAME>/` via `gdrive readonly`, download & visually evaluate `samples/` at Steps `500 / 750 / 1000 / 1250`, alert if stalled > 55 min, recommend early stop once likeness + casual generalization peak (commonly **Step 1000**, saving ~3.5h / ~6 CU), then cancel the schedule (`manage_task kill`) and remind them to disconnect L4.
4. **Stage 4 — Pure-T2I Cross-World Showcase & Wan 2.2 14B I2V**:
   - Back in ComfyUI, run a pure-T2I showcase batch ([examples/lora_showcase_6.json](./examples/lora_showcase_6.json), `workflow: "krea2_turbo_t2i"`, `lora_strength: 0.85`, ~55s/img warm on L4).
   - Animate hero shots with [scripts/run_wan22_i2v.py](./scripts/run_wan22_i2v.py) (`576×768`, `81` frames @ `16fps`, `steps=4`, `split_step=2`, `cfg=1.0`, `shift=5.0`; calls `/free` on the first clip to unload Krea 2, pass `--no-free` on subsequent clips to keep Wan 2.2 hot).

---

## Optional: Fully Headless Cloud Auto-Boot / Auto-Shutdown

For zero-browser unattended `up → batch → down` orchestration with wattage circuit breaking, see [references/architecture-and-tips.md](./references/architecture-and-tips.md#5-headless-colab-ultra-integration-optional).

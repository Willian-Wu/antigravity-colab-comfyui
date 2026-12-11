---
name: krea2-lora-train
description: >-
  Use this skill when the user wants Krea 2 Character LoRA special training
  (角色特训 / 角色 LoRA 微调 / 补盲数据集 / 挑图上传 Google Drive / 训练盯盘监控 /
  选步数发布) on Google Colab L4/A100 using krea2_lora_train_colab.ipynb
  (ostris/ai-toolkit). Covers 8-shot decoupling dataset generation, zero-VRAM
  Colab background model prefetching, strict visual triage & Drive upload,
  caption auditing, scheduled Drive training supervision with early-stop
  selection, and pure-T2I post-training verification.
---

# Krea 2 Character LoRA Special Training (角色特训)

End-to-end 4-stage pipeline for turning a character concept into a reusable **Krea 2 Character LoRA** (`krea2_raw_bf16` trained with `ostris/ai-toolkit` → `krea2_turbo_fp8_scaled` 8-step inference) on a single **Google Colab NVIDIA L4 (24 GB VRAM / 53 GB RAM)**.

Read the full benchmarks, caption checks, and notebook gotchas in [references/character-lora-training.md](./references/character-lora-training.md) before running.

## Hard Rules

1. **Single-L4 discipline**: Never leave `comfyui_krea2_colab.ipynb` and `krea2_lora_train_colab.ipynb` connected to L4 runtimes simultaneously (`~3.42 CU/h` double burn). Always disconnect one runtime before starting the other — all weights and datasets persist safely in `MyDrive/ComfyUI_Krea2/`.
2. **No standard T4 for training or Krea 2 FP8**: Standard 12.7 GB-RAM Colab T4 cannot train Krea 2 LoRAs and OOMs on Krea 2 FP8. Use **L4** (best ROI) or **A100**.
3. **Never poll training in a shell loop**: Use the `schedule` tool (`*/25 * * * *`) to monitor Drive outputs, and cancel it (`manage_task kill`) as soon as training stops or finishes.
4. **No leaked secrets or personal IDs**: Never commit live `trycloudflare.com` URLs, personal Drive IDs/emails, or HF tokens into Git repositories.
5. **Never detach long training via `nohup` in `colab exec`**: Colab's idle reaper tracks the Jupyter kernel's `BUSY` / `IDLE` state, not detached OS background processes. Detaching `ai-toolkit/run.py` with `nohup` / `start_new_session=True` and exiting `colab exec` leaves the kernel `IDLE` and gets the VM reclaimed after ~30 min even at 100% GPU load. In Colab Web UI, Cell 7 already runs foreground; for headless CLI runs, always execute [scripts/run_train_headless.py](./scripts/run_train_headless.py) **foreground** via `colab exec -s <name> --timeout 0 -f ...` (backgrounded on your local machine if needed) so the remote kernel stays genuinely `BUSY` strictly until training finishes.

---

## Stage 1: Parallel Dataset Coverage & Zero-VRAM Model Prefetch

1. **8-Shot Coverage & Decoupling Pack**: If the user only has dark/moody or single-outfit shots, run an 8-shot coverage pack via `comfyui-batch-gen` while ComfyUI is still warm (template: [examples/lora_coverage_8.json](./examples/lora_coverage_8.json)):
   - `2×` clean daylight close-ups (front + 3/4 side profile)
   - `2×` daylight full-body shots (front + back-turn over-the-shoulder)
   - `2×` bright expression/indoor lighting shots
   - `2×` casual outfit-decoupling shots at `lora_strength: 0.78` (no headdress, no signature costume)
2. **Zero-VRAM Background Prefetch**: Simultaneously give the user [scripts/prefetch_l4_models.py](./scripts/prefetch_l4_models.py) to run in Colab Terminal while the GPU renders:
   ```bash
   # Pulls 4x-UltraSharp + krea2_raw_bf16.safetensors (26.28 GB) + Wan 2.2 14B I2V (~38.03 GB)
   nohup python3 /content/prefetch_l4_models.py --groups upscale,lora,i2v > /content/prefetch.log 2>&1 &
   # Or tight Drive quota (~26.35 GB): --groups upscale,lora
   tail -f /content/prefetch.log
   ```
   Wait for `🎉 All selected prefetch tasks completed!` before disconnecting the ComfyUI L4 runtime.

---

## Stage 2: Strict Visual Triage & Google Drive Upload

1. Inspect **every** candidate image with `read_file` — reject hairline/bangs drift (e.g., parted forehead mixed into straight bangs), age/proportion drift, or malformed hands. Curate **15–18 clean images** into `<JOB_DIR>/lora_dataset_17/`.
2. If the `gdrive` CLI is connected:
   - Inspect `MyDrive/ComfyUI_Krea2/datasets/` first (`gdrive readonly search --name-exact "ComfyUI_Krea2" --json`) to reuse any folder already initialized by Colab Cell 2 (e.g., `my_character`) instead of creating duplicates.
   - Upload idempotently via `gdrive mutate upload <file> --parent <FOLDER_ID>`, then verify remote count with `gdrive readonly ls`.

---

## Stage 3: Colab Training, Caption Audit & Scheduled Supervision (盯盘)

Guide the user through `krea2_lora_train_colab.ipynb` on a fresh L4:

1. **Cell 2 (`CHARACTER_CLASS`)**: Set accurately for the domain — e.g., **`"anime girl"`** for anime/painterly characters (do not leave `"young woman"`, which pulls captions toward photorealism).
2. **Cell 3 (`av` & `mutagen`)**: If an older notebook copy hits `No module named 'av'`, run `pip install -q av mutagen` in Colab Terminal and re-run Cell 7 (no runtime restart needed).
3. **Cell 4**: Reuses prefetched `krea2_raw_bf16.safetensors` in 0 seconds.
4. **Cell 5 Caption Sanity Check**: Spot-check 2–3 `.txt` files on Drive (`gdrive readonly download`). Confirm they describe **only pose, outfit, framing, background, and lighting** — never permanent hair/eye color.
5. **Live Two-Column Training Dashboard (`train_dashboard.py`)**:
   - In `krea2_lora_train_colab.ipynb` Cell 7, `ENABLE_LIVE_DASHBOARD = True` automatically tees logs to `/content/train_live.log` and launches [scripts/train_dashboard.py](./scripts/train_dashboard.py) on port `8766` (protected by a random query token) over `cloudflared` or `colab_proxy`: left column shows live step progress bar, Loss, `s/it` & ETA, GPU utilization/VRAM, saved `.safetensors` checkpoints, and grouped preview samples; right column shows a sticky auto-scrolling log panel.
   - For headless CLI runs (`colab exec`), upload `scripts/train_dashboard.py` to `/content/train_dashboard.py` and run [scripts/run_train_headless.py](./scripts/run_train_headless.py) **in the remote kernel foreground** (never detached `nohup`) so Colab sees genuine active kernel execution until training exits:
     ```bash
     colab exec -s <name> --timeout 0 \
       --env TRAIN_CONFIG=/content/krea2_train_config.yaml \
       -f .agents/skills/krea2-lora-train/scripts/run_train_headless.py
     ```
     (Pass `--env AUTO_UNASSIGN=1` if you want the Colab runtime to self-release automatically upon clean exit.)
6. **Scheduled Supervision (`schedule` tool)**:
   - Set `CronExpression: "*/25 * * * *"`, `MaxIterations: 20` (measured L4 `l4_24gb_fp8` cycle: `~37 min` per 250 steps + `~14 min` for 4×1024px samples = **`~50.5 min`**). Alert if stalled `> 55 min`.
   - Download & visually inspect (`read_file`) `samples/` at **Steps 500, 750, 1000, 1250**.
   - **Early-stop sweet spot**: Commonly **Step 1000** (100% locked eyes/hair/face on blank prompts + clean outfit decoupling on casual prompts) — saves **~3.5 hours (~6 CU)** vs running all 2000 steps.
7. **Cell 8 Publish & Shutdown**: Remind the user to leave `PUBLISH_FILENAME` **empty** (or a bare filename, never a directory path), publish to `MyDrive/ComfyUI_Krea2/models/loras/`, cancel the `schedule` task (`manage_task kill`), and **disconnect the training L4 runtime**.

---

## Stage 4: Pure-T2I Cross-World Verification

Back in `comfyui_krea2_colab.ipynb` (using `comfyui-batch-gen`), validate the published LoRA with [examples/lora_showcase_6.json](./examples/lora_showcase_6.json) (`workflow: "krea2_turbo_t2i"`, `lora_strength: 0.85`, `steps: 8`, `cfg: 1.0`; ~55s/img warm on L4). Include `no text, no readable signs, no logos` on urban scenes so Krea 2 does not render the trigger token onto street signs.

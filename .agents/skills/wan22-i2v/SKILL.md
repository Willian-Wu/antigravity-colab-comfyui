---
name: wan22-i2v
description: >-
  Use this skill when the user wants quality-first Image-to-Video (图生视频 /
  动态卡 / Wan 2.2 14B FP8 + LightX2V 4-step) generation against a ComfyUI
  server on NVIDIA L4 (24 GB VRAM) or A100. Covers VRAM handoff from image
  models, 17-node native Wan 2.2 MoE + LightX2V API execution via
  run_wan22_i2v.py, L4-safe resolutions, and avoiding ComfyUI Web UI PNG
  metadata overwrite pitfalls.
---

# Wan 2.2 14B FP8 + LightX2V 4-Step Image-to-Video

Generate high-quality 5-second animated cards / video clips from still illustrations using **Wan 2.2 I2V A14B FP8** (High-Noise + Low-Noise MoE experts) accelerated by **LightX2V 4-step LoRAs** via [scripts/run_wan22_i2v.py](./scripts/run_wan22_i2v.py).

For detailed model paths, node wiring, and troubleshooting, see [references/wan22-i2v-guide.md](./references/wan22-i2v-guide.md).

## Hard Rules

1. **L4 or A100 required**: Do **not** run Wan 2.2 14B FP8 on standard 12.7 GB-RAM Colab T4 (`14.29 GB × 2` + `6.74 GB` UMT5 will OOM crash).
2. **VRAM handoff on first clip**: When switching from Krea 2 / image generation to Wan 2.2 on a 24 GB L4, let `run_wan22_i2v.py` call `POST /free` (default) on the first clip so ComfyUI unloads Krea 2 before loading Wan 2.2 14B. Pass `--no-free` on subsequent clips to keep Wan 2.2 hot in memory.
3. **Never poll in a sleep loop**: Launch `run_wan22_i2v.py` as a backgrounded command with `NotificationTimeoutSeconds: 1200` and wait for completion.
4. **Never drag ComfyUI PNGs onto the blank Web UI canvas**: If the user runs Wan 2.2 in the ComfyUI browser UI, warn them never to drag a ComfyUI-generated PNG onto the canvas (it overwrites the Wan 2.2 workflow with the PNG's embedded Krea 2 graph); always use the `LoadImage` node's upload button instead.
5. **Idle GPU reminder**: Remind the user to disconnect the Colab L4 runtime (`~1.71 CU/h`) once video generation finishes.

---

## Step 1: Verify Wan 2.2 Models on the Server

Probe the live ComfyUI server (e.g., with `comfy_batch.py probe --server "<COMFY_URL>"` or `/object_info/UNETLoader`) and confirm these 6 files exist:
- `diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors` (`14.29 GB`)
- `diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors` (`14.29 GB`)
- `text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` (`6.74 GB`)
- `vae/wan_2.1_vae.safetensors` (`0.25 GB`)
- `loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors` (`1.23 GB`)
- `loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors` (`1.23 GB`)

If missing, prefetch them with zero VRAM impact using `krea2-lora-train`'s `prefetch_l4_models.py --groups i2v`.

---

## Step 2: Run Wan 2.2 I2V via API (`run_wan22_i2v.py`)

First clip (unloads Krea 2 automatically):
```bash
python3 .agents/skills/wan22-i2v/scripts/run_wan22_i2v.py \
  --server "<COMFY_URL>" \
  --image "<INPUT_IMAGE_PATH>" \
  --prompt "<MOTION_PROMPT>" \
  --out "<JOB_DIR>/out_videos/<CLIP_NAME>.mp4" \
  --width 576 --height 768 --length 81 --fps 16 \
  --steps 4 --split-step 2 --cfg 1.0 --shift 5.0 \
  --timeout 1200
```

Subsequent clips in the same session (keep Wan 2.2 hot with `--no-free`):
```bash
python3 .agents/skills/wan22-i2v/scripts/run_wan22_i2v.py \
  --server "<COMFY_URL>" \
  --image "<NEXT_IMAGE_PATH>" \
  --prompt "<MOTION_PROMPT>" \
  --out "<JOB_DIR>/out_videos/<NEXT_CLIP_NAME>.mp4" \
  --width 576 --height 768 --length 81 --fps 16 \
  --steps 4 --split-step 2 --cfg 1.0 --shift 5.0 \
  --no-free --timeout 1200
```

### L4 Parameter Guidelines
- **Vertical illustrations**: `576×768` (or `480×640` if tight on time), `81` frames (`5s @ 16fps`). Avoid full `896×1152` on 24 GB VRAM.
- **Horizontal / landscape**: `768×576` or `832×480`, `81` frames.
- **Motion prompt tips**: Describe camera motion (`slow camera push-in`), secondary physics (`hair and ribbons whipping in the draft`, `drifting snowflakes`, `swirling embers`), and subtle character action (`blinks gracefully`, `swings daggers`).

---

## Step 3: Verify Output & Optional Montage

1. Confirm the downloaded `.mp4` exists and has non-zero size (`ffprobe` or `ls -lh`).
2. Optionally extract start/mid/end frames with `ffmpeg` and inspect with `read_file` to verify motion smoothness and character consistency.
3. If the user generated multiple clips, optionally stitch them into a highlight reel using `ffmpeg` (on Colab Terminal, L4 NVENC hardware encoding runs with near-zero CUDA contention).
4. Remind the user to disconnect the Colab L4 runtime when done.

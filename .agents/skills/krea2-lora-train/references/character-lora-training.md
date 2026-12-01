# Character LoRA Special Training (角色特训) & Wan 2.2 I2V Runbook

Battle-tested end-to-end playbook for turning a single character concept into a **production-grade Krea 2 Character LoRA** (`ostris/ai-toolkit` RAW train → Krea 2 Turbo FP8 8-step inference) plus **Wan 2.2 14B FP8 + LightX2V 4-step Image-to-Video** dynamic cards on a single **Google Colab NVIDIA L4 (24 GB VRAM / 53 GB RAM)**.

---

## 0. Hardware Reality Check (L4 vs A100 vs T4)

| Workload | Colab L4 (`24GB VRAM / 53GB RAM`, `~1.71 CU/h`) | Colab T4 Standard (`15GB VRAM / 12.7GB RAM`) | Colab A100 (`40/80GB VRAM`, `~8.71 CU/h`) |
| :--- | :--- | :--- | :--- |
| **Krea 2 Turbo FP8 + Style Reference** | **Recommended** (`~75–95s/img`) | **OOM crash** (`13.1GB` model > `12.7GB` RAM) | Fast, overkill for FP8 |
| **Krea 2 Turbo FP8 + Character LoRA (T2I)** | **Recommended** (`~50–60s/img` warm) | **OOM crash** (High-RAM T4 works but `4–7 min/img`) | Fast |
| **Krea 2 RAW Character LoRA Training** | **Best ROI** (`l4_24gb_fp8`: `~8.85s/step`, `~50.5 min` per 250-step cycle incl. 4×1024px samples) | Cannot train | Full BF16 (`a100_80gb_bf16`) |
| **Wan 2.2 14B FP8 + LightX2V 4-Step I2V** | **Recommended** (`576×768 × 81 frames`, `~3–6 min/clip` warm) | **OOM crash** (`14.3GB × 2` + `6.7GB` UMT5) | Fast |
| **4x-UltraSharp Upscale (`67MB`)** | Instant | Works cleanly | Instant |

> **Single-L4 Discipline**: Never keep the ComfyUI inference notebook and the LoRA training notebook connected to L4 runtimes simultaneously (double CU burn = `~3.42 CU/h`). Always disconnect one Colab runtime before starting the other — all weights and datasets persist safely in `MyDrive/ComfyUI_Krea2/`.

---

## Stage 1: Parallel Dataset Coverage & Zero-VRAM Model Prefetch (双线并行)

### 1A. Why an 8-Shot Coverage & Decoupling Pack Matters
If a user only has dark/moody or single-outfit story shots (e.g., 10–12 night scenes in one signature costume), training directly on them bakes the night lighting, background, and costume into the trigger word.

While ComfyUI is still warm, generate an **8-shot coverage & decoupling pack** (see [examples/lora_coverage_8.json](../examples/lora_coverage_8.json)) targeting ~40% decoupled images and ~60% signature story images across **15–20 total curated images**:
- **2× Close-ups**: front face + 3/4 side profile in clean daylight/studio bokeh (locks facial anatomy, bangs, eyes, earrings).
- **2× Full-body daylight**: front standing + back-turn over-the-shoulder (locks head-to-body ratio and full silhouette).
- **2× Bright expression & lighting variety**: sunny outdoor bright smile + diffused indoor curious/surprised portrait.
- **2× Casual outfit decoupling** (**critical**): remove signature headdress/costume/weapons completely (e.g., cream sweater in cafe, camel trench coat on sunny street) while keeping exact hair/face/eyes.

**Style Reference strength tuning** (prevents color/costume leakage from the anchor image):
- Daylight / clean-background shots (`01`–`06`): `lora_strength: 0.85`
- Casual outfit-decoupling shots (`07`–`08`): `lora_strength: 0.78` (verified to shed signature costume cleanly while preserving identity 100%)

### 1B. Zero-VRAM Background Model Prefetch (Colab Terminal)
While the L4 GPU renders the 8-shot coverage pack (~10–12 min), saturate Colab's datacenter network (`100+ MiB/s`) with zero VRAM impact using [scripts/prefetch_l4_models.py](../scripts/prefetch_l4_models.py):

1. Drag `scripts/prefetch_l4_models.py` into Colab `/content/`.
2. Run in Colab Terminal (`--groups` supports `upscale`, `lora`, `i2v`; default pulls all `~64.38 GB` in priority order via `/content` SSD staging + HTTP byte verification + `.staging` + `fsync` atomic move to Google Drive):
   ```bash
   # Full prefetch (~64.4 GB: 4x-UltraSharp + Krea 2 RAW BF16 + Wan 2.2 14B FP8 + LightX2V 4-step)
   nohup python3 /content/prefetch_l4_models.py --groups upscale,lora,i2v > /content/prefetch.log 2>&1 &

   # Tight Drive quota (~26.4 GB: only Stage 3 LoRA base + upscaler)
   # nohup python3 /content/prefetch_l4_models.py --groups upscale,lora > /content/prefetch.log 2>&1 &

   tail -f /content/prefetch.log
   ```
3. Wait for `🎉 All selected prefetch tasks completed!` before disconnecting the ComfyUI L4 runtime.

---

## Stage 2: Strict Visual Triage & Google Drive Upload

1. **Inspect EVERY candidate image with `read_file`** (never trust prompts blindly). Aggressively reject images with:
   - Hairline / bangs drift (e.g., parted forehead bangs mixed into a straight-bangs character)
   - Age or head-proportion drift (chibi/younger face)
   - Floating/broken props or malformed hands
2. Stage the clean **15–18 winners** locally (e.g., `<JOB_DIR>/lora_dataset_17/`).
3. **Upload to Google Drive (`MyDrive/ComfyUI_Krea2/datasets/<CHARACTER_NAME>/`)**:
   - If the `gdrive` plugin CLI is installed, **always inspect `MyDrive/ComfyUI_Krea2/datasets/` first** (`gdrive readonly search --name-exact "ComfyUI_Krea2" --json` → `gdrive readonly ls ...`) to see if the user already initialized a folder via Colab Cell 2 (e.g., `my_character`), avoiding duplicate folders.
   - Upload idempotently (skip existing filenames) via `gdrive mutate upload <file> --parent <FOLDER_ID>`, then verify remote count with `gdrive readonly ls`.

---

## Stage 3: LoRA Training, Caption Audit & Drive Monitoring (盯盘)

Open `krea2_lora_train_colab.ipynb` on a fresh L4 (after disconnecting the inference L4).

### Critical Notebook Gotchas
1. **Cell 2 (`CHARACTER_CLASS`)**: Always set accurately for the domain — use **`"anime girl"` / `"anime boy"`** for anime/painterly characters instead of the default `"young woman"` (which pulls Qwen3-VL captions and preview prompts toward photorealism).
2. **Cell 3 (`av` & `mutagen`)**: `ostris/ai-toolkit` imports `av` (PyAV) unconditionally at startup. If Cell 3's fallback pip install skipped it on an older notebook copy, install in Colab Terminal without restarting: `pip install -q av mutagen`, then re-run Cell 7.
3. **Cell 4**: Automatically reuses `MyDrive/ComfyUI_Krea2/models/diffusion_models/krea2_raw_bf16.safetensors` in 0 seconds if Stage 1B prefetched it.
4. **Cell 5 Caption Sanity Check**: Spot-check 2–3 generated `.txt` files on Drive via `gdrive readonly download`. Confirm they describe **only pose, outfit, framing, background, and lighting** — and do **NOT** describe permanent identity traits (hair color/style, eye color, facial features), ensuring those traits bind cleanly to `TRIGGER_WORD`.
5. **Cell 8 (`PUBLISH_FILENAME`)**: Must be **left empty** (auto-names `<job_name>_step<N>.safetensors`) or a **bare filename** — never enter a directory path (the target directory is already fixed to `MyDrive/ComfyUI_Krea2/models/loras/`).

### Automated Drive Monitoring & Early-Stop Strategy (盯盘)
When the user asks you to monitor training ("帮我盯着"):
1. Locate `MyDrive/ComfyUI_Krea2/train_output/<JOB_NAME>/` and its `samples/` subfolder via `gdrive readonly ls`, and download `config.yaml` once to know `steps`, `save_every`, and `trigger_word`.
2. Schedule a recurring check using the `schedule` tool (`CronExpression: "*/25 * * * *"`, `MaxIterations: 20`, `ExactTiming: false`). Keep each tick lightweight (1–2 `gdrive readonly ls` calls) to avoid Google Drive per-minute API rate limits.
3. **Measured L4 Benchmark (`l4_24gb_fp8`, rank 16, 17 images)**:
   - 250 training steps: `~37 min` (`~8.85s/step`)
   - 4× `1024×1024` preview samples (`25` steps): `~14 min` (`~3.5 min/sample`)
   - Total per 250-step cycle: **`~50.5 min`** (alert user of possible Colab disconnect/OOM if **> 55 min** pass with zero new checkpoints or samples).
4. **Visual Inspection & Early-Stop Sweet Spot**:
   - Download & visually inspect (`read_file`) preview samples at **Step 500, 750, 1000, 1250**.
   - Typical convergence on 15–18 clean images (`rank=16, lr=1e-4`):
     - **Step 250**: Early style/face shift (hair/eye color not yet locked).
     - **Step 500**: Strong hair/face/style lock (~90%), eye color still warming up.
     - **Step 750**: Hair & eyes nearly locked, zero outfit bleed on casual prompts.
     - **Step 1000**: **Frequent peak sweet spot** — 100% locked face/eyes/hair on blank prompts AND clean outfit decoupling on casual/modern prompts! Stopping at Step 1000 instead of 2000 saves **~3.5 hours (~6 CU)** and avoids baking in accessories/gloves.
5. **Clean Shutdown**: Once the user stops training and runs Cell 8, **cancel the `schedule` task** (`manage_task kill`) and remind them to **disconnect the training L4 runtime immediately**.

---

## Stage 4: Post-LoRA Cross-World Showcase & Wan 2.2 14B I2V

Reconnect to `comfyui_krea2_colab.ipynb` on L4 (models load from Drive in ~2 min).

### 4A. Pure-T2I LoRA Showcase (`krea2_turbo_t2i`)
- No reference images required! Use `workflow: "krea2_turbo_t2i"`, `lora_name: "<published_lora>.safetensors"`, `lora_strength: 0.85`, `lora_trigger: "<TRIGGER_WORD>"`, `steps: 8`, `cfg: 1.0`.
- See [examples/lora_showcase_6.json](../examples/lora_showcase_6.json).
- **Prompt tip**: Krea 2's text renderer is strong enough to paint trigger words (e.g., `ohwx char`) onto urban billboards/neon signs — include `no text, no readable signs, no logos` in city scenes.
- Measured warm speed on L4: **`~50–60s/image`** (~35% faster than Style Reference).

### 4B. Quality-First Wan 2.2 14B FP8 + LightX2V 4-Step I2V
Use [scripts/run_wan22_i2v.py](../scripts/run_wan22_i2v.py) to drive ComfyUI's native 17-node Wan 2.2 14B FP8 + LightX2V workflow over HTTP:

```bash
python3 .agents/skills/comfyui-batch-gen/scripts/run_wan22_i2v.py \
  --server "<COMFY_URL>" \
  --image "<JOB_DIR>/out/images/04_furnace_showdown.png" \
  --prompt "Anime cinematic dynamic camera push-in, ..." \
  --out "<JOB_DIR>/out_videos/04_furnace_showdown_wan22.mp4" \
  --width 576 --height 768 --length 81 --fps 16 \
  --steps 4 --split-step 2 --cfg 1.0 --shift 5.0
```

Key operational notes:
- **VRAM handoff**: The first clip calls `POST /free` (`{"unload_models": true, "free_memory": true}`) to evict Krea 2 before loading the dual 14B FP8 experts (`wan2.2_i2v_{high,low}_noise_14B_fp8_scaled.safetensors` + `umt5_xxl_fp8_e4m3fn_scaled.safetensors` + `wan_2.1_vae.safetensors` + `wan2.2_i2v_lightx2v_4steps_lora_v1_{high,low}_noise.safetensors`).
- **Subsequent clips**: Pass `--no-free` so Wan 2.2 stays hot in RAM/VRAM and skips cold reload from Drive.
- **L4 safe resolutions**: Vertical `480×640` or `576×768` at `81` frames (`5s @ 16fps`); avoid full `896×1152` on 24GB VRAM.
- **ComfyUI Web UI pitfall**: Never drag a ComfyUI-generated PNG onto the blank canvas when using a Wan 2.2 template — ComfyUI extracts the PNG's embedded metadata and overwrites the canvas with the old Krea 2 graph. Always use the `LoadImage` node's upload button (or `run_wan22_i2v.py`).

# Architecture, Manifest Schema & Advanced Workflows

## 1. Manifest (`prompts.json`) Schema

```json
{
  "job_name": "My Batch Run",
  "deterministic_seeds": true,
  "defaults": {
    "workflow": "krea2_turbo_t2i",
    "unet_name": "auto",
    "clip_name": "auto",
    "vae_name": "auto",
    "width": 1024,
    "height": 1024,
    "steps": 8,
    "cfg": 1.0,
    "sampler_name": "euler",
    "scheduler": "simple",
    "prompt_enhance": false,
    "lora_name": null,
    "lora_strength": 0.8,
    "lora_trigger": "",
    "style_images": []
  },
  "prompts": [
    {
      "slug": "unique_file_stem",
      "prompt": "Detailed visual description...",
      "variants": 1,
      "seed": 123456789
    }
  ]
}
```

### Field Reference
- `workflow`:
  - `krea2_turbo_t2i` (default): Built-in Krea 2 Turbo / RAW text-to-image API graph.
  - `krea2_style_reference`: Built-in Krea 2 Style Reference graph (requires 1–3 local image paths in `style_images`; defaults `lora_name` to `krea2_style_reference.safetensors` at strength `1.0`).
  - `custom` (or direct path to a `.json` file): Any ComfyUI **API-format** workflow (`File -> Export (API)` in ComfyUI).
- `unet_name` / `clip_name` / `vae_name`: Set `"auto"` to automatically select the best matching checkpoint installed on the target ComfyUI server (e.g., `krea2_turbo_fp8_scaled` on L4 or `krea2_turbo_bf16` on A100).
- `steps` / `cfg`:
  - Krea 2 **Turbo**: `steps: 8`, `cfg: 1.0`
  - Krea 2 **RAW**: `steps: 52`, `cfg: 3.5`
- `variants`: Integer `1..50`. Expands one prompt entry into `<slug>_v1`..`<slug>_vN` with distinct seeds (`seed + i` if `seed` is given).
- `deterministic_seeds`: When `true` and `seed` is omitted, derives a reproducible seed from `sha256(slug)`.

---

## 2. Using Arbitrary Custom ComfyUI API Workflows (FLUX.2 / Qwen-Image / SDXL)

1. In ComfyUI, build/open your workflow and click **File → Export (API)** to save `my_workflow_api.json`.
2. Either insert placeholder tokens directly in the JSON (`{{prompt}}`, `{{seed}}`, `{{width}}`, `{{height}}`, `{{steps}}`, `{{cfg}}`, `{{filename_prefix}}`, `{{image1}}`..`{{image3}}`) **or** use dot-path `overrides` in `prompts.json`:

```json
{
  "defaults": {
    "workflow": "custom",
    "custom_workflow_path": "./my_flux2_api.json"
  },
  "prompts": [
    {
      "slug": "product_hero_01",
      "prompt": "Studio macro photograph of a matte black mechanical keyboard...",
      "overrides": {
        "6.inputs.text": "Studio macro photograph of a matte black mechanical keyboard...",
        "3.inputs.steps": 24,
        "3.inputs.cfg": 3.5
      }
    }
  ]
}
```

---

## 3. Style Reference Batch Example

```json
{
  "job_name": "Consistent Brand Illustration Pack",
  "defaults": {
    "workflow": "krea2_style_reference",
    "style_images": ["./refs/brand_style_01.png"],
    "lora_name": "krea2_style_reference.safetensors",
    "lora_strength": 1.0,
    "width": 1024,
    "height": 1024,
    "steps": 8,
    "cfg": 1.0
  },
  "prompts": [
    { "slug": "icon_rocket", "prompt": "A stylized rocket launching through clouds" },
    { "slug": "icon_compass", "prompt": "An ornate brass explorer compass on an old map" }
  ]
}
```

`comfy_batch.py` hashes `./refs/brand_style_01.png` and uploads it once to ComfyUI's `input/` directory before reusing it across all items.

---

## 4. Colab Compute Unit (CU) Cost Budgeting

Reference rates on Google Colab:
- **L4 (24 GB VRAM)**: `~1.71 CU/h` — Best ROI for Krea 2 Turbo FP8 (~8–15s/image steady state → ~250–400 images per hour → ~0.004–0.007 CU/image).
- **A100 (80 GB VRAM)**: `~8.71 CU/h` (~5× L4 cost) — Reserve for BF16 full precision, 2K multi-pass upscaling, or LoRA training.

Always shut down the Colab runtime after a batch finishes.

---

## 5. Headless `colab-ultra` Integration (Optional)

By default, this skill connects to an already-running ComfyUI instance (such as `antigravity-colab-comfyui` started in Colab). If the user wants **zero-browser unattended boot → batch → auto-shutdown with wattage circuit breaking**, pair this skill with `lgyStoic/colab-ultra`:

1. Start a GPU session headlessly: `colab-ultra up -s l4 --gpu L4`
2. Run a remote script via `colab-ultra exec -s l4 -p <project> -f <script.py>` that launches ComfyUI headlessly on `127.0.0.1:8188` and invokes `comfy_batch.py run --server http://127.0.0.1:8188 ...` inside the Colab VM, writing outputs straight to `/content/drive/MyDrive/ColabUltra/<project>/runs/`.
3. Shut down and verify release: `colab-ultra down -s l4`.

# Wan 2.2 14B FP8 + LightX2V 4-Step I2V Technical Guide

## 1. Required Models (`Comfy-Org/Wan_2.2_ComfyUI_Repackaged`)

All 6 files total `~38.03 GB` and are placed under `MyDrive/ComfyUI_Krea2/models/`:

| Subdir | Filename | Size |
| :--- | :--- | :---: |
| `diffusion_models/` | `wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors` | 14.29 GB |
| `diffusion_models/` | `wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors` | 14.29 GB |
| `text_encoders/` | `umt5_xxl_fp8_e4m3fn_scaled.safetensors` | 6.74 GB |
| `vae/` | `wan_2.1_vae.safetensors` | 0.25 GB |
| `loras/` | `wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors` | 1.23 GB |
| `loras/` | `wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors` | 1.23 GB |

> Note: Wan 2.2 14B uses `wan_2.1_vae.safetensors` (not `wan2.2_vae.safetensors`, which is for the 5B TI2V model).

## 2. 17-Node Native ComfyUI Graph Architecture

`scripts/run_wan22_i2v.py` builds this exact native ComfyUI API graph:
1. `LoadImage` → `WanImageToVideo.start_image`
2. `CLIPLoader` (`umt5_xxl_fp8_e4m3fn_scaled.safetensors`, `type="wan"`) → positive & negative `CLIPTextEncode`
3. `VAELoader` (`wan_2.1_vae.safetensors`) → `WanImageToVideo.vae` & `VAEDecode.vae`
4. `UNETLoader` (High Noise) → `LoraLoaderModelOnly` (`lightx2v_4steps_lora_v1_high_noise`) → `ModelSamplingSD3(shift=5.0)` → `KSamplerAdvanced` (`steps=4, start_at_step=0, end_at_step=2, add_noise="enable", return_with_leftover_noise="enable", cfg=1.0, sampler="euler", scheduler="simple"`)
5. `UNETLoader` (Low Noise) → `LoraLoaderModelOnly` (`lightx2v_4steps_lora_v1_low_noise`) → `ModelSamplingSD3(shift=5.0)` → `KSamplerAdvanced` (`steps=4, start_at_step=2, end_at_step=10000, add_noise="disable", return_with_leftover_noise="disable", cfg=1.0, sampler="euler", scheduler="simple"`)
6. `VAEDecode` → `CreateVideo(fps=16.0)` → `SaveVideo(format="mp4", codec="auto")`

## 3. Troubleshooting

- **ComfyUI Web UI overwrites Wan 2.2 template when dragging an image**: Always use the `LoadImage` node's **Choose file to upload** button instead of dropping a ComfyUI-generated PNG onto the blank canvas.
- **OOM on L4 (24 GB)**: Reduce resolution from `576×768` to `480×640` or frame length from `81` to `65`, and ensure `/free` ran if Krea 2 was previously loaded.
- **HTTP 530 tunnel drop**: Check Colab Cell 5 and re-run `run_wan22_i2v.py` with the new `--server` URL.

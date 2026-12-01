#!/usr/bin/env python3
"""Colab L4 background model prefetcher (zero GPU/VRAM usage).

Downloads Krea 2 RAW BF16 (for LoRA training), 4x-UltraSharp (for 2K/4K upscale),
and Wan 2.2 I2V 14B FP8 + LightX2V 4-step LoRAs (quality-first I2V) into
/content/drive/MyDrive/ComfyUI_Krea2/models/ via local SSD staging + atomic fsync.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request

DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/ComfyUI_Krea2"
DEFAULT_COMFY_DIR = "/content/ComfyUI"
DEFAULT_TMP_DIR = "/content/.l4_prefetch_tmp"

MODELS = [
    # Priority 1: Upscaler (tiny, immediately usable in ComfyUI)
    {
        "group": "upscale",
        "subdir": "upscale_models",
        "filename": "4x-UltraSharp.safetensors",
        "approx_gb": 0.07,
        "url": "https://huggingface.co/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.safetensors",
    },
    # Priority 2: LoRA training base model (shared with krea2_lora_train_colab.ipynb Cell 4)
    {
        "group": "lora",
        "subdir": "diffusion_models",
        "filename": "krea2_raw_bf16.safetensors",
        "approx_gb": 26.28,
        "url": "https://huggingface.co/Comfy-Org/Krea-2/resolve/main/diffusion_models/krea2_raw_bf16.safetensors",
    },
    # Priority 3: Wan 2.2 I2V 14B FP8 (quality-first) + LightX2V 4-step speedup LoRAs
    {
        "group": "i2v",
        "subdir": "vae",
        "filename": "wan_2.1_vae.safetensors",
        "approx_gb": 0.25,
        "url": "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors",
    },
    {
        "group": "i2v",
        "subdir": "loras",
        "filename": "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
        "approx_gb": 1.23,
        "url": "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
    },
    {
        "group": "i2v",
        "subdir": "loras",
        "filename": "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
        "approx_gb": 1.23,
        "url": "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
    },
    {
        "group": "i2v",
        "subdir": "text_encoders",
        "filename": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        "approx_gb": 6.74,
        "url": "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
    },
    {
        "group": "i2v",
        "subdir": "diffusion_models",
        "filename": "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
        "approx_gb": 14.29,
        "url": "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
    },
    {
        "group": "i2v",
        "subdir": "diffusion_models",
        "filename": "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
        "approx_gb": 14.29,
        "url": "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
    },
]


def get_remote_size(url: str) -> int | None:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "curl/8.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            val = resp.headers.get("Content-Length")
            return int(val) if val and val.isdigit() else None
    except Exception as exc:
        print(f"⚠️ HEAD size check failed for {url}: {exc}", flush=True)
        return None


def is_complete(path: str, expected_size: int | None) -> bool:
    if not os.path.isfile(path):
        return False
    actual = os.path.getsize(path)
    if expected_size is not None:
        return actual == expected_size
    return actual > 0


def ensure_aria2c() -> None:
    if shutil.which("aria2c"):
        return
    print("📦 Installing aria2...", flush=True)
    subprocess.run(["apt-get", "update", "-qq"], check=True)
    subprocess.run(["apt-get", "install", "-y", "-qq", "aria2"], check=True)


def atomic_copy(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    staging = dst + ".staging"
    if os.path.exists(staging):
        os.remove(staging)
    total = os.path.getsize(src)
    copied = 0
    next_pct = 25
    chunk = 16 * 1024 * 1024
    print(f"📤 Atomic copy -> Drive: {os.path.basename(dst)} ({total / 1e9:.2f} GB)", flush=True)
    with open(src, "rb") as fsrc, open(staging, "wb") as fdst:
        while True:
            buf = fsrc.read(chunk)
            if not buf:
                break
            fdst.write(buf)
            copied += len(buf)
            pct = int(copied * 100 / total) if total else 100
            if pct >= next_pct:
                print(f"   ... {pct}%", flush=True)
                next_pct += 25
        fdst.flush()
        os.fsync(fdst.fileno())
    if os.path.getsize(staging) != total:
        os.remove(staging)
        raise RuntimeError(f"Copy size mismatch: {dst}")
    os.replace(staging, dst)


def ensure_comfy_upscale_symlink(comfy_dir: str, drive_root: str) -> None:
    if not os.path.isdir(comfy_dir):
        return
    drive_upscale = os.path.join(drive_root, "models", "upscale_models")
    comfy_upscale = os.path.join(comfy_dir, "models", "upscale_models")
    os.makedirs(drive_upscale, exist_ok=True)
    if os.path.islink(comfy_upscale):
        if os.readlink(comfy_upscale) == drive_upscale:
            return
        os.unlink(comfy_upscale)
    elif os.path.isdir(comfy_upscale):
        for name in os.listdir(comfy_upscale):
            s = os.path.join(comfy_upscale, name)
            d = os.path.join(drive_upscale, name)
            if not os.path.exists(d):
                shutil.move(s, d)
        shutil.rmtree(comfy_upscale)
    os.symlink(drive_upscale, comfy_upscale)
    print(f"🔗 Linked {comfy_upscale} -> {drive_upscale}", flush=True)


def download_file(url: str, local_dest: str, expected_size: int | None) -> None:
    os.makedirs(os.path.dirname(local_dest), exist_ok=True)
    aria2_meta = local_dest + ".aria2"
    if os.path.exists(local_dest) and not os.path.exists(aria2_meta) and not is_complete(local_dest, expected_size):
        os.remove(local_dest)
    cmd = [
        "aria2c",
        "-x", "16",
        "-s", "16",
        "-k", "1M",
        "--continue=true",
        "--auto-file-renaming=false",
        "--console-log-level=warn",
        "--summary-interval=15",
        "-d", os.path.dirname(local_dest),
        "-o", os.path.basename(local_dest),
        url,
    ]
    subprocess.run(cmd, check=True)
    if not is_complete(local_dest, expected_size):
        raise RuntimeError(f"Downloaded size mismatch for {local_dest}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prefetch LoRA + Upscale + Wan 2.2 I2V models on Colab L4.")
    parser.add_argument(
        "--groups",
        default="upscale,lora,i2v",
        help="Comma-separated groups to download: upscale,lora,i2v (default: all)",
    )
    parser.add_argument("--drive-root", default=DEFAULT_DRIVE_ROOT)
    parser.add_argument("--comfy-dir", default=DEFAULT_COMFY_DIR)
    parser.add_argument("--tmp-dir", default=DEFAULT_TMP_DIR)
    parser.add_argument("--dry-run", action="store_true", help="List planned downloads without fetching.")
    args = parser.parse_args()

    selected = {g.strip().lower() for g in args.groups.split(",") if g.strip()}
    valid = {"upscale", "lora", "i2v"}
    unknown = selected - valid
    if unknown:
        print(f"❌ Unknown group(s): {sorted(unknown)}. Valid: {sorted(valid)}", file=sys.stderr)
        return 2

    plan = [m for m in MODELS if m["group"] in selected]
    total_gb = sum(m["approx_gb"] for m in plan)
    print(f"📋 Prefetch plan ({len(plan)} files, ~{total_gb:.2f} GB total):", flush=True)
    for m in plan:
        dst = os.path.join(args.drive_root, "models", m["subdir"], m["filename"])
        print(f"  [{m['group']:7s}] {m['approx_gb']:5.2f} GB -> {dst}", flush=True)

    if args.dry_run:
        return 0

    if not os.path.isdir(os.path.dirname(args.drive_root)):
        print(f"❌ Google Drive mount not found near {args.drive_root}. Mount Drive first.", file=sys.stderr)
        return 1

    ensure_aria2c()
    os.makedirs(args.drive_root, exist_ok=True)
    os.makedirs(args.tmp_dir, exist_ok=True)

    drive_free_gb = shutil.disk_usage(args.drive_root).free / 1e9
    local_free_gb = shutil.disk_usage(args.tmp_dir).free / 1e9
    print(f"💾 Free space — Drive: {drive_free_gb:.1f} GB | Local tmp: {local_free_gb:.1f} GB", flush=True)

    if "upscale" in selected:
        ensure_comfy_upscale_symlink(args.comfy_dir, args.drive_root)

    for idx, m in enumerate(plan, 1):
        dst = os.path.join(args.drive_root, "models", m["subdir"], m["filename"])
        expected = get_remote_size(m["url"])
        need_gb = (expected / 1e9) if expected else m["approx_gb"]

        if is_complete(dst, expected):
            print(f"[{idx}/{len(plan)}] ⏭️ Already complete in Drive: {m['filename']} ({need_gb:.2f} GB)", flush=True)
            continue

        cur_drive_free = shutil.disk_usage(args.drive_root).free / 1e9
        cur_local_free = shutil.disk_usage(args.tmp_dir).free / 1e9
        if cur_drive_free < need_gb + 1.0:
            print(
                f"[{idx}/{len(plan)}] ⚠️ Drive free space ({cur_drive_free:.1f} GB) < needed ({need_gb:.2f} GB + 1 GB margin). "
                f"Skipping {m['filename']}.",
                flush=True,
            )
            continue
        if cur_local_free < need_gb + 1.0:
            print(
                f"[{idx}/{len(plan)}] ⚠️ Local /content tmp space ({cur_local_free:.1f} GB) < needed ({need_gb:.2f} GB + 1 GB margin). "
                f"Skipping {m['filename']}.",
                flush=True,
            )
            continue

        if os.path.exists(dst):
            print(f"🧹 Removing partial Drive file: {dst}", flush=True)
            os.remove(dst)

        tmp_file = os.path.join(args.tmp_dir, m["filename"])
        print(f"[{idx}/{len(plan)}] ⬇️ Downloading {m['filename']} ({need_gb:.2f} GB)...", flush=True)
        download_file(m["url"], tmp_file, expected)
        atomic_copy(tmp_file, dst)
        os.remove(tmp_file)
        print(f"[{idx}/{len(plan)}] ✅ Ready in Drive: {dst}", flush=True)

    print("🎉 All selected prefetch tasks completed!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

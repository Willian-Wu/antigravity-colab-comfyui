#!/usr/bin/env python3
"""Submit a Wan 2.2 14B FP8 + LightX2V 4-step I2V job to ComfyUI API and download MP4."""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

DEFAULT_NEG = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
    "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
    "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
    "杂乱的背景，三条腿，背景人很多，倒着走"
)


def api_json(base: str, path: str, payload: dict | None = None, timeout: int = 30) -> dict:
    url = base.rstrip("/") + path
    headers = {"User-Agent": "wan22-i2v-runner/1.0"}
    data = None
    method = "GET"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
        method = "POST"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
        return json.loads(raw.decode("utf-8")) if raw else {}


def upload_image(base: str, local_path: str) -> str:
    with open(local_path, "rb") as f:
        raw = f.read()
    digest = hashlib.sha256(raw).hexdigest()[:16]
    ext = os.path.splitext(local_path)[1].lower() or ".png"
    remote_name = f"wan22_ref_{digest}{ext}"
    mime = mimetypes.guess_type(local_path)[0] or "image/png"
    boundary = f"----ComfyBoundary{uuid.uuid4().hex}"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{remote_name}"\r\n'
        f"Content-Type: {mime}\r\n\r\n"
    ).encode("utf-8") + raw + (
        f"\r\n--{boundary}\r\n"
        f'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'
        f"--{boundary}--\r\n"
    ).encode("utf-8")
    req = urllib.request.Request(
        base.rstrip("/") + "/upload/image",
        data=body,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": "wan22-i2v-runner/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        resp = json.loads(r.read().decode("utf-8"))
    return resp["name"]


def build_wan22_i2v_graph(
    image_name: str,
    prompt: str,
    negative: str,
    width: int,
    height: int,
    length: int,
    fps: int,
    steps: int,
    split_step: int,
    cfg: float,
    shift: float,
    seed: int,
    prefix: str,
    use_lightx2v: bool = True,
) -> dict:
    graph = {
        "1": {
            "class_type": "LoadImage",
            "inputs": {"image": image_name},
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                "type": "wan",
            },
        },
        "3": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": prompt, "clip": ["2", 0]},
        },
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": negative, "clip": ["2", 0]},
        },
        "5": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": "wan_2.1_vae.safetensors"},
        },
        "6": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
                "weight_dtype": "default",
            },
        },
        "7": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
                "weight_dtype": "default",
            },
        },
    }

    if use_lightx2v:
        graph["8"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["6", 0],
                "lora_name": "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
                "strength_model": 1.0,
            },
        }
        graph["9"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["7", 0],
                "lora_name": "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
                "strength_model": 1.0,
            },
        }
        high_src, low_src = ["8", 0], ["9", 0]
    else:
        high_src, low_src = ["6", 0], ["7", 0]

    graph.update({
        "10": {
            "class_type": "ModelSamplingSD3",
            "inputs": {"model": high_src, "shift": shift},
        },
        "11": {
            "class_type": "ModelSamplingSD3",
            "inputs": {"model": low_src, "shift": shift},
        },
        "12": {
            "class_type": "WanImageToVideo",
            "inputs": {
                "positive": ["3", 0],
                "negative": ["4", 0],
                "vae": ["5", 0],
                "width": width,
                "height": height,
                "length": length,
                "batch_size": 1,
                "start_image": ["1", 0],
            },
        },
        "13": {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": ["10", 0],
                "add_noise": "enable",
                "noise_seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": "euler",
                "scheduler": "simple",
                "positive": ["12", 0],
                "negative": ["12", 1],
                "latent_image": ["12", 2],
                "start_at_step": 0,
                "end_at_step": split_step,
                "return_with_leftover_noise": "enable",
            },
        },
        "14": {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": ["11", 0],
                "add_noise": "disable",
                "noise_seed": 0,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": "euler",
                "scheduler": "simple",
                "positive": ["12", 0],
                "negative": ["12", 1],
                "latent_image": ["13", 0],
                "start_at_step": split_step,
                "end_at_step": 10000,
                "return_with_leftover_noise": "disable",
            },
        },
        "15": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["14", 0], "vae": ["5", 0]},
        },
        "16": {
            "class_type": "CreateVideo",
            "inputs": {"images": ["15", 0], "fps": float(fps)},
        },
        "17": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["16", 0],
                "filename_prefix": prefix,
                "format": "mp4",
                "codec": "auto",
            },
        },
    })
    return graph


def find_video_artifact(outputs: dict) -> dict | None:
    for node_out in outputs.values():
        if not isinstance(node_out, dict):
            continue
        for key in ("images", "videos", "gifs"):
            items = node_out.get(key)
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict) and item.get("filename"):
                        return item
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Wan 2.2 14B FP8 I2V on ComfyUI.")
    parser.add_argument("--server", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative", default=DEFAULT_NEG)
    parser.add_argument("--out", required=True, help="Local output .mp4 path")
    parser.add_argument("--width", type=int, default=576)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--length", type=int, default=81)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--split-step", type=int, default=2)
    parser.add_argument("--cfg", type=float, default=1.0)
    parser.add_argument("--shift", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--no-free", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    seed = args.seed if args.seed > 0 else random.randint(1, 2**48 - 1)
    prefix = "video/" + os.path.splitext(os.path.basename(args.out))[0]
    graph = build_wan22_i2v_graph(
        image_name=os.path.basename(args.image),
        prompt=args.prompt,
        negative=args.negative,
        width=args.width,
        height=args.height,
        length=args.length,
        fps=args.fps,
        steps=args.steps,
        split_step=args.split_step,
        cfg=args.cfg,
        shift=args.shift,
        seed=seed,
        prefix=prefix,
    )
    if args.dry_run:
        print(json.dumps({"nodes": len(graph), "seed": seed, "size": f"{args.width}x{args.height}x{args.length}"}))
        return 0

    if not args.no_free:
        try:
            api_json(args.server, "/free", {"unload_models": True, "free_memory": True})
            print("🧹 Freed cached models on ComfyUI before loading Wan 2.2 14B.", flush=True)
        except Exception as exc:
            print(f"⚠️ /free skipped: {exc}", flush=True)

    remote_name = upload_image(args.server, args.image)
    print(f"📤 Uploaded image: {args.image} -> {remote_name}", flush=True)
    graph["1"]["inputs"]["image"] = remote_name

    client_id = uuid.uuid4().hex
    t0 = time.time()
    try:
        resp = api_json(args.server, "/prompt", {"prompt": graph, "client_id": client_id}, timeout=60)
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")
        print(f"❌ Prompt rejected ({err.code}): {detail}", file=sys.stderr)
        return 1

    prompt_id = resp.get("prompt_id")
    if not prompt_id:
        print(f"❌ Unexpected /prompt response: {resp}", file=sys.stderr)
        return 1
    print(f"🎬 Queued Wan 2.2 I2V job: prompt_id={prompt_id} | {args.width}x{args.height} | {args.length} frames | {args.steps} steps | seed={seed}", flush=True)

    deadline = t0 + args.timeout
    artifact = None
    while time.time() < deadline:
        time.sleep(5)
        try:
            hist = api_json(args.server, f"/history/{prompt_id}", timeout=30)
        except Exception as exc:
            print(f"⚠️ Transient history error (retrying): {exc}", flush=True)
            continue
        if prompt_id not in hist:
            continue
        entry = hist[prompt_id]
        status = entry.get("status", {})
        if status.get("status_str") == "error":
            print(f"❌ Execution error: {json.dumps(status, ensure_ascii=False)}", file=sys.stderr)
            return 1
        artifact = find_video_artifact(entry.get("outputs", {}))
        if artifact:
            break
        if status.get("completed"):
            print(f"⚠️ Completed without recognizable video output: {json.dumps(entry.get('outputs', {}), ensure_ascii=False)}", file=sys.stderr)
            return 1

    if not artifact:
        print(f"❌ Timed out after {args.timeout}s waiting for {prompt_id}", file=sys.stderr)
        return 1

    elapsed = time.time() - t0
    qs = urllib.parse.urlencode({
        "filename": artifact["filename"],
        "subfolder": artifact.get("subfolder", ""),
        "type": artifact.get("type", "output"),
    })
    dl_url = args.server.rstrip("/") + "/view?" + qs
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    req = urllib.request.Request(dl_url, headers={"User-Agent": "wan22-i2v-runner/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r, open(args.out, "wb") as f:
        while True:
            chunk = r.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    size_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(json.dumps({
        "status": "ok",
        "prompt_id": prompt_id,
        "elapsed_s": round(elapsed, 1),
        "remote_file": artifact["filename"],
        "local_path": args.out,
        "size_mb": round(size_mb, 2),
        "seed": seed,
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

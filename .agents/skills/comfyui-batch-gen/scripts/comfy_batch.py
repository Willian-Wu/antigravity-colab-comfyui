#!/usr/bin/env python3
"""Zero-dependency ComfyUI unattended batch image generation runner.

Supports:
  - Native Krea 2 Turbo / RAW Text-to-Image API workflow (`krea2_turbo_t2i`)
  - Native Krea 2 Style Reference API workflow (`krea2_style_reference`)
  - Arbitrary exported ComfyUI API-format workflow JSON (`custom`)
  - Auto model resolution (`auto`) for L4 FP8 / A100 BF16 / INT8
  - Resumable runs (`--skip-existing` + `results.jsonl`)
  - SHA-256 deduplicated reference image uploads (`/upload/image`)
  - Retries with backoff + consecutive-error circuit breaker
  - Incremental dark-mode visual HTML gallery (`gallery.html`)
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import mimetypes
import os
import random
import re
import signal
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Preferred auto-selection order when unet_name / clip_name is "auto"
AUTO_UNET_PRIORITY = [
    "krea2_turbo_fp8_scaled.safetensors",
    "krea2_turbo_bf16.safetensors",
    "krea2_turbo_int8_convrot.safetensors",
    "krea2_turbo_fp8.safetensors",
    "krea2_raw_fp8_scaled.safetensors",
    "krea2_raw_bf16.safetensors",
]
AUTO_CLIP_PRIORITY = [
    "qwen3vl_4b_fp8_scaled.safetensors",
    "qwen3vl_4b_bf16.safetensors",
    "qwen3vl_4b_int8_convrot.safetensors",
]
AUTO_VAE_PRIORITY = [
    "qwen_image_vae.safetensors",
]

# Heuristic average seconds per 1MP image for rough cost estimation
EST_SECONDS_PER_IMAGE = {
    "krea2_turbo_t2i": 12.0,
    "krea2_style_reference": 18.0,
    "custom": 20.0,
}

# Colab compute unit rates (reference: L4 1.71 CU/h, A100 8.71 CU/h)
CU_PER_HOUR = {"L4": 1.71, "A100": 8.71}

SYSTEM_PROMPT_REFINE = (
    "You are an expert prompt engineer for text-to-image models. Your task is to expand "
    "the user's prompt into a highly effective image-generation prompt. Output one cohesive "
    "plain-prose paragraph with no bullets, markdown, or meta commentary.\n\nUser's Input:\n"
)

SLUG_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,120}$")


def normalize_server_url(url: str) -> str:
    url = url.strip().rstrip("/")
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"Invalid server URL (must start with http:// or https://): {url}")
    return url


def http_request_json(
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 30.0,
) -> Any:
    data = None
    headers = {"Accept": "application/json", "User-Agent": "comfyui-batch-gen/1.0"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        return json.loads(raw.decode("utf-8")) if raw else {}


def http_download_bytes(url: str, timeout: float = 120.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "comfyui-batch-gen/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def http_upload_image(server: str, local_path: Path, remote_name: str, timeout: float = 120.0) -> dict[str, Any]:
    """Upload a local image file to ComfyUI /upload/image via multipart/form-data."""
    boundary = f"----ComfyBatch{uuid.uuid4().hex}"
    mime_type = mimetypes.guess_type(str(local_path))[0] or "application/octet-stream"
    file_bytes = local_path.read_bytes()

    parts: list[bytes] = []
    # overwrite=true ensures deterministic filename reuse
    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="overwrite"\r\n\r\n'
            f"true\r\n"
        ).encode("utf-8")
    )
    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="type"\r\n\r\n'
            f"input\r\n"
        ).encode("utf-8")
    )
    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="image"; filename="{remote_name}"\r\n'
            f"Content-Type: {mime_type}\r\n\r\n"
        ).encode("utf-8")
        + file_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)

    req = urllib.request.Request(
        f"{server}/upload/image",
        data=body,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Content-Length": str(len(body)),
            "User-Agent": "comfyui-batch-gen/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def extract_combo_options(object_info: dict[str, Any], node_name: str, input_key: str) -> list[str]:
    """Extract dropdown string list from ComfyUI /object_info response (supports v1 and v2 schemas)."""
    node_meta = object_info.get(node_name) or {}
    req_inputs = (node_meta.get("input") or {}).get("required") or {}
    spec = req_inputs.get(input_key)
    if not spec or not isinstance(spec, list):
        return []
    first = spec[0]
    if isinstance(first, list):
        return [x for x in first if isinstance(x, str)]
    if first == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict):
        opts = spec[1].get("options")
        if isinstance(opts, list):
            return [x for x in opts if isinstance(x, str)]
    return []


def probe_server_info(server: str, timeout: float = 20.0) -> dict[str, Any]:
    stats = http_request_json(f"{server}/system_stats", timeout=timeout)
    queue = http_request_json(f"{server}/queue", timeout=timeout)

    def safe_obj(node: str) -> dict[str, Any]:
        try:
            return http_request_json(f"{server}/object_info/{urllib.parse.quote(node)}", timeout=timeout)
        except Exception:
            return {}

    unets = extract_combo_options(safe_obj("UNETLoader"), "UNETLoader", "unet_name")
    clips = extract_combo_options(safe_obj("CLIPLoader"), "CLIPLoader", "clip_name")
    vaes = extract_combo_options(safe_obj("VAELoader"), "VAELoader", "vae_name")
    loras = extract_combo_options(safe_obj("LoraLoaderModelOnly"), "LoraLoaderModelOnly", "lora_name")

    return {
        "server": server,
        "system": stats.get("system", {}),
        "devices": stats.get("devices", []),
        "queue_running": len(queue.get("queue_running", [])),
        "queue_pending": len(queue.get("queue_pending", [])),
        "models": {
            "unet": unets,
            "clip": clips,
            "vae": vaes,
            "lora": loras,
        },
    }


def pick_model(requested: str, available: list[str], priority: list[str], fallback: str) -> str:
    if requested and requested != "auto":
        return requested
    for candidate in priority:
        if candidate in available:
            return candidate
    return available[0] if available else fallback


@dataclass
class BatchItem:
    slug: str
    prompt: str
    workflow: str
    width: int
    height: int
    seed: int
    steps: int
    cfg: float
    sampler_name: str
    scheduler: str
    unet_name: str
    clip_name: str
    vae_name: str
    prompt_enhance: bool
    lora_name: str | None
    lora_strength: float
    lora_trigger: str
    style_images: list[str]
    custom_workflow_path: str | None
    overrides: dict[str, Any]
    filename_prefix: str


def load_manifest(manifest_path: Path) -> tuple[dict[str, Any], list[BatchItem], list[str]]:
    """Load, expand variants, and validate a batch manifest JSON file."""
    errors: list[str] = []
    if not manifest_path.is_file():
        return {}, [], [f"Manifest file not found: {manifest_path}"]

    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {}, [], [f"Invalid JSON in manifest: {exc}"]

    if not isinstance(raw, dict):
        return {}, [], ["Manifest root must be a JSON object."]

    defaults = raw.get("defaults") or {}
    if not isinstance(defaults, dict):
        return raw, [], ["'defaults' must be a JSON object."]

    raw_items = raw.get("prompts") or raw.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        return raw, [], ["Manifest must contain a non-empty 'prompts' (or 'items') list."]

    base_dir = manifest_path.parent
    expanded: list[BatchItem] = []
    seen_slugs: set[str] = set()

    for idx, entry in enumerate(raw_items, start=1):
        if not isinstance(entry, dict):
            errors.append(f"Item #{idx}: must be an object.")
            continue

        merged = {**defaults, **entry}
        base_slug = str(merged.get("slug") or f"img_{idx:03d}").strip()
        prompt = str(merged.get("prompt") or "").strip()
        if not prompt:
            errors.append(f"Item #{idx} ({base_slug}): 'prompt' is required and cannot be empty.")
            continue

        workflow = str(merged.get("workflow") or "krea2_turbo_t2i").strip()
        custom_wf_path = merged.get("custom_workflow_path")
        if workflow not in ("krea2_turbo_t2i", "krea2_style_reference", "custom"):
            # Allow passing a file path directly as workflow
            candidate = Path(workflow)
            if not candidate.is_absolute():
                candidate = base_dir / candidate
            if candidate.is_file():
                custom_wf_path = str(candidate)
                workflow = "custom"
            else:
                errors.append(
                    f"Item #{idx} ({base_slug}): unsupported workflow '{workflow}' "
                    "(use krea2_turbo_t2i, krea2_style_reference, custom, or a valid API JSON path)."
                )
                continue

        if workflow == "custom":
            if not custom_wf_path:
                errors.append(f"Item #{idx} ({base_slug}): 'custom_workflow_path' is required for custom workflow.")
                continue
            cpath = Path(str(custom_wf_path))
            if not cpath.is_absolute():
                cpath = base_dir / cpath
            if not cpath.is_file():
                errors.append(f"Item #{idx} ({base_slug}): custom workflow file not found: {cpath}")
                continue
            custom_wf_path = str(cpath.resolve())

        width = int(merged.get("width", 1024))
        height = int(merged.get("height", 1024))
        if width < 256 or height < 256 or width % 8 != 0 or height % 8 != 0:
            errors.append(f"Item #{idx} ({base_slug}): width/height ({width}x{height}) must be >=256 and divisible by 8.")

        unet_name = str(merged.get("unet_name") or "auto")
        clip_name = str(merged.get("clip_name") or "auto")
        vae_name = str(merged.get("vae_name") or "auto")

        is_raw = "raw" in unet_name.lower()
        steps = int(merged.get("steps", 52 if is_raw else 8))
        cfg = float(merged.get("cfg", 3.5 if is_raw else 1.0))
        sampler_name = str(merged.get("sampler_name") or "euler")
        scheduler = str(merged.get("scheduler") or "simple")
        prompt_enhance = bool(merged.get("prompt_enhance", False))

        lora_name_raw = merged.get("lora_name")
        lora_name = str(lora_name_raw).strip() if lora_name_raw else None
        if workflow == "krea2_style_reference" and not lora_name:
            lora_name = "krea2_style_reference.safetensors"
        lora_strength = float(merged.get("lora_strength", 1.0 if workflow == "krea2_style_reference" else 0.8))
        lora_trigger = str(merged.get("lora_trigger") or "").strip()

        raw_styles = merged.get("style_images") or []
        if isinstance(raw_styles, str):
            raw_styles = [raw_styles]
        style_images: list[str] = []
        for s_img in raw_styles:
            sp = Path(str(s_img))
            if not sp.is_absolute():
                sp = base_dir / sp
            if not sp.is_file():
                errors.append(f"Item #{idx} ({base_slug}): style image not found: {sp}")
            else:
                style_images.append(str(sp.resolve()))

        if workflow == "krea2_style_reference":
            if not style_images:
                errors.append(f"Item #{idx} ({base_slug}): krea2_style_reference requires at least 1 image in 'style_images'.")
            elif len(style_images) > 3:
                errors.append(f"Item #{idx} ({base_slug}): krea2_style_reference supports at most 3 'style_images'.")

        overrides = merged.get("overrides") or {}
        if not isinstance(overrides, dict):
            errors.append(f"Item #{idx} ({base_slug}): 'overrides' must be a JSON object.")
            overrides = {}

        variants = int(merged.get("variants", 1))
        if variants < 1 or variants > 50:
            errors.append(f"Item #{idx} ({base_slug}): 'variants' must be between 1 and 50.")
            continue

        base_seed = merged.get("seed")
        for v in range(variants):
            slug = f"{base_slug}_v{v + 1}" if variants > 1 else base_slug
            if not SLUG_RE.match(slug):
                errors.append(f"Item #{idx}: invalid slug '{slug}' (use letters, digits, _, -, .).")
                continue
            if slug in seen_slugs:
                errors.append(f"Duplicate slug detected: '{slug}'.")
                continue
            seen_slugs.add(slug)

            if base_seed is None:
                # Deterministic per-slug seed if manifest sets deterministic_seeds=true, else random
                if raw.get("deterministic_seeds"):
                    seed = int(hashlib.sha256(slug.encode("utf-8")).hexdigest()[:12], 16)
                else:
                    seed = random.randint(1, 2**50 - 1)
            else:
                seed = int(base_seed) + v

            expanded.append(
                BatchItem(
                    slug=slug,
                    prompt=prompt,
                    workflow=workflow,
                    width=width,
                    height=height,
                    seed=seed,
                    steps=steps,
                    cfg=cfg,
                    sampler_name=sampler_name,
                    scheduler=scheduler,
                    unet_name=unet_name,
                    clip_name=clip_name,
                    vae_name=vae_name,
                    prompt_enhance=prompt_enhance,
                    lora_name=lora_name,
                    lora_strength=lora_strength,
                    lora_trigger=lora_trigger,
                    style_images=style_images,
                    custom_workflow_path=custom_wf_path,
                    overrides=overrides,
                    filename_prefix=str(merged.get("filename_prefix") or f"batch_{slug}"),
                )
            )

    return raw, expanded, errors


def build_krea2_turbo_t2i_api(item: BatchItem) -> dict[str, Any]:
    """Construct verified ComfyUI API prompt graph for Krea 2 Turbo / RAW T2I."""
    final_prompt = item.prompt
    if item.lora_name and item.lora_trigger and item.lora_trigger.lower() not in final_prompt.lower():
        final_prompt = f"{final_prompt}, {item.lora_trigger}"

    graph: dict[str, Any] = {
        "10": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": item.unet_name, "weight_dtype": "default"},
        },
        "11": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": item.clip_name, "type": "krea2", "device": "default"},
        },
        "12": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": item.vae_name},
        },
        "5": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": item.width, "height": item.height, "batch_size": 1},
        },
    }

    model_ref = ["10", 0]
    if item.lora_name:
        graph["15"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["10", 0],
                "lora_name": item.lora_name,
                "strength_model": item.lora_strength,
            },
        }
        model_ref = ["15", 0]

    if item.prompt_enhance:
        graph["18"] = {"class_type": "PrimitiveStringMultiline", "inputs": {"value": SYSTEM_PROMPT_REFINE}}
        graph["19"] = {"class_type": "PrimitiveStringMultiline", "inputs": {"value": final_prompt}}
        graph["17"] = {
            "class_type": "StringConcatenate",
            "inputs": {"string_a": ["18", 0], "string_b": ["19", 0], "delimiter": ""},
        }
        graph["16"] = {
            "class_type": "TextGenerate",
            "inputs": {
                "clip": ["11", 0],
                "prompt": ["17", 0],
                "max_length": 512,
                "sampling_mode": "on",
                "sampling_mode.temperature": 0.7,
                "sampling_mode.top_k": 64,
                "sampling_mode.top_p": 0.95,
                "sampling_mode.min_p": 0.05,
                "sampling_mode.repetition_penalty": 1.05,
                "sampling_mode.seed": item.seed % (2**31 - 1),
                "sampling_mode.presence_penalty": 0.0,
                "thinking": False,
                "use_default_template": True,
                "mtp": "auto",
            },
        }
        text_input: Any = ["16", 0]
    else:
        text_input = final_prompt

    graph["6"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {"clip": ["11", 0], "text": text_input},
    }
    graph["13"] = {
        "class_type": "ConditioningZeroOut",
        "inputs": {"conditioning": ["6", 0]},
    }
    graph["3"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": item.seed,
            "steps": item.steps,
            "cfg": item.cfg,
            "sampler_name": item.sampler_name,
            "scheduler": item.scheduler,
            "denoise": 1.0,
            "model": model_ref,
            "positive": ["6", 0],
            "negative": ["13", 0],
            "latent_image": ["5", 0],
        },
    }
    graph["8"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["3", 0], "vae": ["12", 0]},
    }
    graph["29"] = {
        "class_type": "SaveImage",
        "inputs": {"filename_prefix": item.filename_prefix, "images": ["8", 0]},
    }
    return graph


def build_krea2_style_reference_api(item: BatchItem, uploaded_names: list[str]) -> dict[str, Any]:
    """Construct verified ComfyUI API prompt graph for Krea 2 Style Reference."""
    graph: dict[str, Any] = {
        "10": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": item.unet_name, "weight_dtype": "default"},
        },
        "11": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": item.clip_name, "type": "krea2", "device": "default"},
        },
        "12": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": item.vae_name},
        },
        "15": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["10", 0],
                "lora_name": item.lora_name or "krea2_style_reference.safetensors",
                "strength_model": item.lora_strength,
            },
        },
        "64": {
            "class_type": "ModelSamplingFlux",
            "inputs": {
                "model": ["15", 0],
                "max_shift": 1.15,
                "base_shift": 0.5,
                "width": item.width,
                "height": item.height,
            },
        },
    }

    encode_inputs: dict[str, Any] = {
        "clip": ["11", 0],
        "vae": ["12", 0],
        "prompt": item.prompt,
    }
    for idx, img_name in enumerate(uploaded_names[:3], start=1):
        node_id = str(70 + idx)
        graph[node_id] = {"class_type": "LoadImage", "inputs": {"image": img_name}}
        encode_inputs[f"image{idx}"] = [node_id, 0]

    graph["52"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": encode_inputs}
    graph["53"] = {
        "class_type": "FluxKontextMultiReferenceLatentMethod",
        "inputs": {"conditioning": ["52", 0], "reference_latents_method": "index_timestep_zero"},
    }
    graph["13"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["53", 0]}}
    graph["57"] = {
        "class_type": "CFGGuider",
        "inputs": {
            "model": ["64", 0],
            "positive": ["53", 0],
            "negative": ["13", 0],
            "cfg": item.cfg,
        },
    }
    graph["59"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": item.sampler_name}}
    graph["60"] = {
        "class_type": "BasicScheduler",
        "inputs": {
            "model": ["64", 0],
            "scheduler": item.scheduler,
            "steps": item.steps,
            "denoise": 1.0,
        },
    }
    graph["61"] = {
        "class_type": "EmptyLatentImage",
        "inputs": {"width": item.width, "height": item.height, "batch_size": 1},
    }
    graph["63"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": item.seed}}
    graph["58"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["63", 0],
            "guider": ["57", 0],
            "sampler": ["59", 0],
            "sigmas": ["60", 0],
            "latent_image": ["61", 0],
        },
    }
    graph["62"] = {"class_type": "VAEDecode", "inputs": {"samples": ["58", 0], "vae": ["12", 0]}}
    graph["29"] = {
        "class_type": "SaveImage",
        "inputs": {"filename_prefix": item.filename_prefix, "images": ["62", 0]},
    }
    return graph


def substitute_placeholders(obj: Any, mapping: dict[str, Any]) -> Any:
    if isinstance(obj, dict):
        return {k: substitute_placeholders(v, mapping) for k, v in obj.items()}
    if isinstance(obj, list):
        return [substitute_placeholders(v, mapping) for v in obj]
    if isinstance(obj, str):
        if obj in mapping:
            return mapping[obj]
        out = obj
        for token, val in mapping.items():
            if token in out:
                out = out.replace(token, str(val))
        return out
    return obj


def apply_overrides(graph: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Apply dot-path overrides like '3.inputs.steps': 20 onto a ComfyUI API prompt dict."""
    for path, value in overrides.items():
        parts = path.split(".")
        if len(parts) < 2:
            raise ValueError(f"Invalid override path '{path}' (expected '<node_id>.inputs.<key>').")
        cur: Any = graph
        for key in parts[:-1]:
            if not isinstance(cur, dict) or key not in cur:
                raise KeyError(f"Override path '{path}' missing segment '{key}'.")
            cur = cur[key]
        cur[parts[-1]] = value
    return graph


def build_custom_api(item: BatchItem, uploaded_names: list[str]) -> dict[str, Any]:
    assert item.custom_workflow_path is not None
    template = json.loads(Path(item.custom_workflow_path).read_text(encoding="utf-8"))
    mapping: dict[str, Any] = {
        "{{prompt}}": item.prompt,
        "{{seed}}": item.seed,
        "{{width}}": item.width,
        "{{height}}": item.height,
        "{{steps}}": item.steps,
        "{{cfg}}": item.cfg,
        "{{filename_prefix}}": item.filename_prefix,
        "{{unet_name}}": item.unet_name,
        "{{clip_name}}": item.clip_name,
        "{{vae_name}}": item.vae_name,
    }
    for idx, name in enumerate(uploaded_names, start=1):
        mapping[f"{{{{image{idx}}}}}"] = name
    graph = substitute_placeholders(template, mapping)
    return apply_overrides(graph, item.overrides)


def submit_and_wait(
    server: str,
    prompt_graph: dict[str, Any],
    client_id: str,
    timeout: float = 600.0,
    poll_interval: float = 2.0,
) -> tuple[str, list[dict[str, Any]]]:
    """Submit a ComfyUI API prompt, poll /history until completion, and return output image descriptors."""
    res = http_request_json(
        f"{server}/prompt",
        method="POST",
        payload={"prompt": prompt_graph, "client_id": client_id},
        timeout=60.0,
    )
    if res.get("node_errors"):
        raise RuntimeError(f"ComfyUI node validation errors: {json.dumps(res['node_errors'], ensure_ascii=False)}")
    prompt_id = res.get("prompt_id")
    if not prompt_id:
        raise RuntimeError(f"ComfyUI /prompt did not return prompt_id: {res}")

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        hist = http_request_json(f"{server}/history/{urllib.parse.quote(prompt_id)}", timeout=30.0)
        entry = hist.get(prompt_id)
        if entry:
            status = entry.get("status") or {}
            if status.get("status_str") == "error":
                msgs = status.get("messages") or []
                raise RuntimeError(f"ComfyUI execution failed for {prompt_id}: {msgs}")
            outputs = entry.get("outputs") or {}
            images: list[dict[str, Any]] = []
            for node_out in outputs.values():
                if isinstance(node_out, dict) and isinstance(node_out.get("images"), list):
                    images.extend(node_out["images"])
            if images or status.get("completed"):
                return prompt_id, images
        time.sleep(poll_interval)

    raise TimeoutError(f"Timed out after {timeout:.0f}s waiting for prompt_id={prompt_id}")


def render_gallery(out_dir: Path, title: str = "ComfyUI Batch Gallery") -> Path:
    """Build a standalone dark-mode HTML contact sheet from results.jsonl."""
    ledger = out_dir / "results.jsonl"
    latest_by_slug: dict[str, dict[str, Any]] = {}
    if ledger.is_file():
        for line in ledger.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "slug" in rec:
                    latest_by_slug[rec["slug"]] = rec
            except json.JSONDecodeError:
                continue

    records = list(latest_by_slug.values())
    ok_cnt = sum(1 for r in records if r.get("status") in ("ok", "skipped"))
    fail_cnt = sum(1 for r in records if r.get("status") == "failed")
    cards: list[str] = []
    for rec in records:
        slug = html.escape(str(rec.get("slug", "")))
        status = str(rec.get("status", "unknown"))
        prompt_text = html.escape(str(rec.get("prompt", "")))
        rel_img = rec.get("image_rel")
        elapsed = rec.get("elapsed_s")
        seed = rec.get("seed", "")
        err = html.escape(str(rec.get("error", "")))
        badge_cls = "ok" if status in ("ok", "skipped") else "err"
        meta = f"seed: {seed}" + (f" · {elapsed:.1f}s" if isinstance(elapsed, (int, float)) else "")
        if rel_img and (out_dir / rel_img).is_file():
            img_tag = f'<a href="{html.escape(rel_img)}" target="_blank"><img src="{html.escape(rel_img)}" loading="lazy" alt="{slug}" /></a>'
        else:
            img_tag = f'<div class="placeholder">{err or "No image"}</div>'
        cards.append(
            f"""<article class="card">
  {img_tag}
  <div class="body">
    <div class="row"><strong>{slug}</strong><span class="badge {badge_cls}">{html.escape(status)}</span></div>
    <div class="meta">{html.escape(meta)}</div>
    <p class="prompt" title="{prompt_text}">{prompt_text}</p>
  </div>
</article>"""
        )

    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)}</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin: 0; padding: 24px; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #0f1115; color: #e6e8ee; }}
  header {{ display: flex; flex-wrap: wrap; gap: 12px; align-items: baseline; justify-content: space-between; margin-bottom: 20px; border-bottom: 1px solid #242936; padding-bottom: 12px; }}
  h1 {{ margin: 0; font-size: 20px; }}
  .stats {{ color: #9aa4b2; font-size: 14px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 16px; }}
  .card {{ background: #171a21; border: 1px solid #252b38; border-radius: 10px; overflow: hidden; display: flex; flex-direction: column; }}
  .card img {{ width: 100%; aspect-ratio: 1 / 1; object-fit: cover; display: block; background: #0b0d11; }}
  .placeholder {{ width: 100%; aspect-ratio: 1 / 1; display: flex; align-items: center; justify-content: center; padding: 16px; box-sizing: border-box; color: #f87171; background: #1b1418; font-size: 13px; text-align: center; }}
  .body {{ padding: 12px; display: flex; flex-direction: column; gap: 6px; }}
  .row {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
  .badge {{ font-size: 11px; padding: 2px 8px; border-radius: 999px; text-transform: uppercase; }}
  .badge.ok {{ background: #143524; color: #4ade80; }}
  .badge.err {{ background: #3b151a; color: #f87171; }}
  .meta {{ font-size: 12px; color: #8c96a6; }}
  .prompt {{ margin: 0; font-size: 12px; color: #cbd2de; line-height: 1.45; display: -webkit-box; -webkit-line-clamp: 4; -webkit-box-orient: vertical; overflow: hidden; }}
</style>
</head>
<body>
  <header>
    <h1>{html.escape(title)}</h1>
    <div class="stats">Total: {len(records)} · Succeeded: {ok_cnt} · Failed: {fail_cnt}</div>
  </header>
  <main class="grid">
    {"".join(cards)}
  </main>
</body>
</html>
"""
    gallery_path = out_dir / "gallery.html"
    gallery_path.write_text(page, encoding="utf-8")
    return gallery_path


def cmd_probe(args: argparse.Namespace) -> int:
    server = normalize_server_url(args.server)
    info = probe_server_info(server, timeout=args.timeout)
    if args.json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0

    print(f"Server   : {info['server']}")
    for dev in info["devices"]:
        vram_tot = dev.get("vram_total", 0) / (1024**3)
        vram_free = dev.get("vram_free", 0) / (1024**3)
        print(f"Device   : {dev.get('name', 'unknown')} (VRAM free {vram_free:.1f} / {vram_tot:.1f} GB)")
    print(f"Queue    : running={info['queue_running']}, pending={info['queue_pending']}")
    for kind in ("unet", "clip", "vae", "lora"):
        items = info["models"][kind]
        preview = ", ".join(items[:8]) + (f" (+{len(items) - 8} more)" if len(items) > 8 else "")
        print(f"{kind.upper():8s} : {preview or '(none detected)'}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).resolve()
    raw, items, errors = load_manifest(manifest_path)

    server_info = None
    if args.server:
        server = normalize_server_url(args.server)
        try:
            server_info = probe_server_info(server, timeout=20.0)
        except Exception as exc:
            errors.append(f"Failed to probe server {server}: {exc}")

    if server_info and not errors:
        models = server_info["models"]
        for it in items:
            if it.workflow == "custom":
                continue
            if it.unet_name != "auto" and models["unet"] and it.unet_name not in models["unet"]:
                errors.append(f"[{it.slug}] unet_name not found on server: {it.unet_name}")
            if it.clip_name != "auto" and models["clip"] and it.clip_name not in models["clip"]:
                errors.append(f"[{it.slug}] clip_name not found on server: {it.clip_name}")
            if it.vae_name != "auto" and models["vae"] and it.vae_name not in models["vae"]:
                errors.append(f"[{it.slug}] vae_name not found on server: {it.vae_name}")
            if it.lora_name and models["lora"] and it.lora_name not in models["lora"]:
                errors.append(f"[{it.slug}] lora_name not found on server: {it.lora_name}")

    est_sec = sum(EST_SECONDS_PER_IMAGE.get(it.workflow, 15.0) * (it.steps / 8.0 if it.workflow != "custom" else 1.0) for it in items)
    est_hours = est_sec / 3600.0
    summary = {
        "valid": len(errors) == 0,
        "manifest": str(manifest_path),
        "total_images": len(items),
        "workflows": sorted({it.workflow for it in items}),
        "estimated_seconds": round(est_sec, 1),
        "estimated_cu_l4": round(est_hours * CU_PER_HOUR["L4"], 3),
        "estimated_cu_a100": round(est_hours * CU_PER_HOUR["A100"], 3),
        "errors": errors,
    }
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        if errors:
            print("❌ Manifest validation FAILED:")
            for e in errors:
                print(f"  - {e}")
        else:
            print(f"✅ Manifest valid: {len(items)} image(s) | workflows={summary['workflows']}")
            print(
                f"⏱️  Rough estimate: ~{est_sec / 60.0:.1f} min "
                f"(L4 ≈ {summary['estimated_cu_l4']:.3f} CU | A100 ≈ {summary['estimated_cu_a100']:.3f} CU)"
            )
    return 0 if not errors else 1


def cmd_run(args: argparse.Namespace) -> int:
    server = normalize_server_url(args.server)
    manifest_path = Path(args.manifest).resolve()
    out_dir = Path(args.out).resolve()
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / "results.jsonl"

    raw, items, errors = load_manifest(manifest_path)
    if errors:
        print("❌ Manifest validation failed before run:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    if args.limit and args.limit > 0:
        items = items[: args.limit]

    run_log_path = out_dir / "run.log"

    def log_msg(msg: str, *, err: bool = False) -> None:
        ts = time.strftime("%H:%M:%S")
        stream = sys.stderr if err else sys.stdout
        print(msg, file=stream, flush=True)
        try:
            with run_log_path.open("a", encoding="utf-8") as lf:
                lf.write(f"[{ts}] {msg}\n")
        except Exception:
            pass

    dash_httpd = None
    dash_state = None
    dash_url: str | None = None
    if getattr(args, "dashboard", False):
        scripts_dir = str(Path(__file__).resolve().parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import batch_dashboard  # type: ignore

        try:
            dash_httpd, dash_state, dash_url = batch_dashboard.start_background_dashboard(
                manifest_path,
                out_dir,
                server_url=server,
                port=int(getattr(args, "dashboard_port", 8765)),
                log_path=run_log_path,
            )
            log_msg(f"📊 Live dashboard: {dash_url}")
            if getattr(args, "dashboard_open", False) or getattr(args, "dashboard_open_app", None):
                batch_dashboard.open_dashboard_url(
                    dash_url,
                    app_name=getattr(args, "dashboard_open_app", None),
                )
        except OSError as exc:
            log_msg(f"⚠️  Could not start live dashboard on port {args.dashboard_port}: {exc}", err=True)

    # Probe server once to resolve "auto" weights
    log_msg(f"🔌 Connecting to ComfyUI: {server}")
    try:
        server_info = probe_server_info(server, timeout=30.0)
    except Exception:
        if dash_state is not None:
            dash_state.stop()
        if dash_httpd is not None:
            dash_httpd.shutdown()
            dash_httpd.server_close()
        raise
    avail = server_info["models"]
    client_id = f"comfy-batch-{uuid.uuid4().hex[:8]}"

    interrupted = False

    def handle_sigint(signum: int, frame: Any) -> None:
        nonlocal interrupted
        interrupted = True
        log_msg("\n🛑 Interrupted! Requesting ComfyUI /interrupt...")
        try:
            http_request_json(f"{server}/interrupt", method="POST", payload={}, timeout=5.0)
        except Exception:
            pass

    signal.signal(signal.SIGINT, handle_sigint)

    # Deduplicated reference image upload cache: sha256 -> remote filename
    upload_cache: dict[str, str] = {}

    def ensure_uploaded(local_str: str) -> str:
        lp = Path(local_str)
        digest = hashlib.sha256(lp.read_bytes()).hexdigest()[:16]
        if digest in upload_cache:
            return upload_cache[digest]
        remote_name = f"batch_ref_{digest}{lp.suffix.lower() or '.png'}"
        res = http_upload_image(server, lp, remote_name)
        stored = res.get("name") or remote_name
        upload_cache[digest] = stored
        log_msg(f"📤 Uploaded reference image: {lp.name} -> {stored}")
        return stored

    def append_ledger(rec: dict[str, Any]) -> None:
        with ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    job_title = str(raw.get("job_name") or manifest_path.stem)
    started_all = time.monotonic()
    completed = 0
    skipped = 0
    failed = 0
    consecutive_errors = 0
    gen_times: list[float] = []

    try:
        for idx, item in enumerate(items, start=1):
            if interrupted:
                break

            existing_out = next(
                (
                    cand
                    for ext in (".png", ".jpg", ".jpeg", ".webp")
                    if (cand := images_dir / f"{item.slug}{ext}").is_file() and cand.stat().st_size > 1024
                ),
                None,
            )
            if args.skip_existing and existing_out is not None:
                skipped += 1
                log_msg(f"[{idx}/{len(items)}] ⏭️  Skip existing: {item.slug}")
                append_ledger(
                    {
                        "slug": item.slug,
                        "status": "skipped",
                        "prompt": item.prompt,
                        "seed": item.seed,
                        "image_rel": f"images/{existing_out.name}",
                        "ts": int(time.time()),
                    }
                )
                continue

            # Resolve auto model names
            resolved_item = BatchItem(
                **{
                    **item.__dict__,
                    "unet_name": pick_model(item.unet_name, avail["unet"], AUTO_UNET_PRIORITY, AUTO_UNET_PRIORITY[0]),
                    "clip_name": pick_model(item.clip_name, avail["clip"], AUTO_CLIP_PRIORITY, AUTO_CLIP_PRIORITY[0]),
                    "vae_name": pick_model(item.vae_name, avail["vae"], AUTO_VAE_PRIORITY, AUTO_VAE_PRIORITY[0]),
                }
            )

            last_err: str | None = None
            t0 = time.monotonic()
            for attempt in range(1, args.retries + 2):
                if interrupted:
                    break
                try:
                    uploaded_refs = [ensure_uploaded(p) for p in resolved_item.style_images]
                    if resolved_item.workflow == "krea2_turbo_t2i":
                        prompt_graph = build_krea2_turbo_t2i_api(resolved_item)
                    elif resolved_item.workflow == "krea2_style_reference":
                        prompt_graph = build_krea2_style_reference_api(resolved_item, uploaded_refs)
                    else:
                        prompt_graph = build_custom_api(resolved_item, uploaded_refs)

                    prompt_id, out_imgs = submit_and_wait(
                        server=server,
                        prompt_graph=prompt_graph,
                        client_id=client_id,
                        timeout=args.timeout,
                        poll_interval=args.poll_interval,
                    )
                    if not out_imgs:
                        raise RuntimeError(f"ComfyUI returned no output images for prompt_id={prompt_id}")

                    img_desc = out_imgs[0]
                    query = urllib.parse.urlencode(
                        {
                            "filename": img_desc["filename"],
                            "subfolder": img_desc.get("subfolder", ""),
                            "type": img_desc.get("type", "output"),
                        }
                    )
                    img_bytes = http_download_bytes(f"{server}/view?{query}", timeout=120.0)
                    if len(img_bytes) < 1024:
                        raise RuntimeError(f"Downloaded image too small ({len(img_bytes)} bytes)")

                    ext = Path(img_desc["filename"]).suffix.lower() or ".png"
                    final_out = images_dir / f"{item.slug}{ext}"
                    final_out.write_bytes(img_bytes)

                    elapsed = time.monotonic() - t0
                    gen_times.append(elapsed)
                    completed += 1
                    consecutive_errors = 0
                    last_err = None
                    log_msg(
                        f"[{idx}/{len(items)}] ✅ {item.slug} ({elapsed:.1f}s, {len(img_bytes) / 1024:.0f} KB)"
                    )
                    append_ledger(
                        {
                            "slug": item.slug,
                            "status": "ok",
                            "prompt": item.prompt,
                            "seed": item.seed,
                            "prompt_id": prompt_id,
                            "elapsed_s": round(elapsed, 2),
                            "bytes": len(img_bytes),
                            "image_rel": f"images/{final_out.name}",
                            "ts": int(time.time()),
                        }
                    )
                    break
                except Exception as exc:
                    last_err = f"{type(exc).__name__}: {exc}"
                    if attempt <= args.retries and not interrupted:
                        backoff = min(30, 3 * attempt)
                        log_msg(
                            f"[{idx}/{len(items)}] ⚠️  Attempt {attempt} failed for {item.slug}: {last_err}. Retrying in {backoff}s..."
                        )
                        time.sleep(backoff)

            if last_err is not None and not interrupted:
                failed += 1
                consecutive_errors += 1
                log_msg(f"[{idx}/{len(items)}] ❌ Failed {item.slug}: {last_err}")
                append_ledger(
                    {
                        "slug": item.slug,
                        "status": "failed",
                        "prompt": item.prompt,
                        "seed": item.seed,
                        "error": last_err,
                        "ts": int(time.time()),
                    }
                )

            render_gallery(out_dir, title=job_title)

            if consecutive_errors >= args.max_consecutive_errors:
                log_msg(
                    f"🛑 Circuit breaker tripped: {consecutive_errors} consecutive failures. "
                    "Stopping batch cleanly; re-run with --skip-existing once server is healthy.",
                    err=True,
                )
                break
    finally:
        if dash_state is not None:
            dash_state.stop()
        if dash_httpd is not None:
            dash_httpd.shutdown()
            dash_httpd.server_close()

    gallery_path = render_gallery(out_dir, title=job_title)
    total_elapsed = time.monotonic() - started_all
    avg_s = (sum(gen_times) / len(gen_times)) if gen_times else 0.0

    summary = {
        "total": len(items),
        "completed": completed,
        "skipped": skipped,
        "failed": failed,
        "interrupted": interrupted,
        "elapsed_s": round(total_elapsed, 2),
        "avg_s_per_image": round(avg_s, 2),
        "out_dir": str(out_dir),
        "images_dir": str(images_dir),
        "gallery_path": str(gallery_path),
        "ledger_path": str(ledger_path),
        "run_log_path": str(run_log_path),
        "dashboard_url": dash_url,
    }

    if args.json_summary:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(
            f"\n🏁 Batch finished: completed={completed}, skipped={skipped}, failed={failed}, "
            f"elapsed={total_elapsed:.1f}s (avg {avg_s:.1f}s/img)"
        )
        print(f"🖼️  Gallery: {gallery_path}")

    return 0 if (failed == 0 and not interrupted) else 1


def cmd_gallery(args: argparse.Namespace) -> int:
    out_dir = Path(args.out).resolve()
    gp = render_gallery(out_dir, title=args.title or out_dir.name)
    print(f"🖼️  Gallery written: {gp}")
    return 0


def cmd_dashboard(args: argparse.Namespace) -> int:
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import batch_dashboard  # type: ignore

    argv = ["--manifest", args.manifest, "--out", args.out, "--port", str(args.port)]
    if args.server:
        argv.extend(["--server", args.server])
    if args.open:
        argv.append("--open")
    if args.open_app:
        argv.extend(["--open-app", args.open_app])
    return batch_dashboard.main(argv)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ComfyUI unattended batch image generation runner.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe", help="Check ComfyUI connectivity, GPU, queue, and available models.")
    p_probe.add_argument("--server", required=True, help="ComfyUI base URL (e.g. https://xxxx.trycloudflare.com)")
    p_probe.add_argument("--timeout", type=float, default=20.0)
    p_probe.add_argument("--json", action="store_true")
    p_probe.set_defaults(func=cmd_probe)

    p_val = sub.add_parser("validate", help="Zero-GPU dry-run validation and CU cost estimation.")
    p_val.add_argument("--manifest", required=True, help="Path to prompts.json")
    p_val.add_argument("--server", help="Optional ComfyUI URL to verify model names exist on server")
    p_val.add_argument("--json", action="store_true")
    p_val.set_defaults(func=cmd_validate)

    p_run = sub.add_parser("run", help="Run unattended resumable batch image generation.")
    p_run.add_argument("--server", required=True, help="ComfyUI base URL")
    p_run.add_argument("--manifest", required=True, help="Path to prompts.json")
    p_run.add_argument("--out", required=True, help="Local output directory for images, ledger, and gallery")
    p_run.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    p_run.add_argument("--retries", type=int, default=2, help="Retries per image on transient failure")
    p_run.add_argument("--max-consecutive-errors", type=int, default=3, help="Circuit breaker threshold")
    p_run.add_argument("--timeout", type=float, default=600.0, help="Per-image timeout in seconds")
    p_run.add_argument("--poll-interval", type=float, default=2.0, help="History poll interval in seconds")
    p_run.add_argument("--limit", type=int, default=0, help="Optional cap on number of images to run")
    p_run.add_argument("--dashboard", action="store_true", help="Launch live two-column progress dashboard while running")
    p_run.add_argument("--dashboard-port", type=int, default=8765, help="Port for live dashboard (default: 8765)")
    p_run.add_argument("--dashboard-open", action="store_true", help="Open live dashboard in browser on startup")
    p_run.add_argument("--dashboard-open-app", default=None, help="Optional macOS browser app (e.g. 'Microsoft Edge')")
    p_run.add_argument("--json-summary", action="store_true", help="Print machine-readable JSON summary at end")
    p_run.set_defaults(func=cmd_run)

    p_gal = sub.add_parser("gallery", help="Rebuild gallery.html from existing results.jsonl.")
    p_gal.add_argument("--out", required=True, help="Output directory containing results.jsonl")
    p_gal.add_argument("--title", help="Custom HTML title")
    p_gal.set_defaults(func=cmd_gallery)

    p_dash = sub.add_parser("dashboard", help="Serve standalone live two-column progress dashboard for a batch job.")
    p_dash.add_argument("--manifest", required=True, help="Path to prompts.json")
    p_dash.add_argument("--out", required=True, help="Batch output directory")
    p_dash.add_argument("--server", default="", help="Optional ComfyUI base URL for live queue polling")
    p_dash.add_argument("--port", type=int, default=8765, help="Local listen port (default: 8765)")
    p_dash.add_argument("--open", action="store_true", help="Open dashboard in browser")
    p_dash.add_argument("--open-app", default=None, help="Optional macOS browser app (e.g. 'Microsoft Edge')")
    p_dash.set_defaults(func=cmd_dashboard)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

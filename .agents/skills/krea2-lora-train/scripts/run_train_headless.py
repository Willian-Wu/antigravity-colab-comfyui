#!/usr/bin/env python3
"""Foreground-bound headless runner for ostris/ai-toolkit on Google Colab CLI.

Why this exists:
  Google Colab's idle reaper monitors the Jupyter kernel's execution state
  (`BUSY` vs `IDLE`), NOT detached background OS processes. Launching
  `ai-toolkit/run.py` via `nohup` / `start_new_session=True` inside `colab exec`
  and exiting immediately leaves the Jupyter kernel `IDLE`, causing Colab to
  reclaim the VM after ~30 minutes even at 100% GPU utilization.

How this fixes it:
  Run this script IN THE FOREGROUND of the remote Jupyter kernel via:

      colab exec -s a100 --timeout 0 \
        --env TRAIN_CONFIG=/content/krea2_train_config.yaml \
        -f scripts/run_train_headless.py

  (Background the `colab exec` command locally if desired.)
  While `ai-toolkit/run.py` is running, this script stays in the foreground of
  the Colab kernel so Colab sees genuine active execution (`BUSY`), streams
  output to both the live log file (consumed by `train_dashboard.py`) and
  stdout, and cleanly shuts down the dashboard + tunnel the moment training
  exits so the kernel immediately returns to `IDLE`.
"""

from __future__ import annotations

import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional

DASHBOARD_RAW_URL = (
    "https://raw.githubusercontent.com/Willian-Wu/antigravity-colab-comfyui/main/"
    ".agents/skills/krea2-lora-train/scripts/train_dashboard.py"
)


def parse_config_metadata(config_path: Path) -> dict[str, Any]:
    """Extract job_name, training_folder, and steps from ai-toolkit YAML config."""
    meta: dict[str, Any] = {
        "job_name": "Krea 2 LoRA",
        "training_folder": "/content/drive/MyDrive/ComfyUI_Krea2/train_output",
        "steps": 1000,
    }
    if not config_path.is_file():
        return meta
    raw = config_path.read_text(encoding="utf-8", errors="replace")
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(raw) or {}
        cfg = data.get("config") or {}
        if cfg.get("name"):
            meta["job_name"] = str(cfg["name"])
        procs = cfg.get("process") or []
        if procs and isinstance(procs, list) and isinstance(procs[0], dict):
            p0 = procs[0]
            if p0.get("training_folder"):
                meta["training_folder"] = str(p0["training_folder"])
            train = p0.get("train") or {}
            if train.get("steps"):
                meta["steps"] = int(train["steps"])
        return meta
    except Exception:
        pass

    # Pure-stdlib regex fallback when PyYAML is not installed.
    m_name = re.search(r"^\s+name:\s*['\"]?([^'\"\n#]+?)['\"]?\s*$", raw, re.MULTILINE)
    if m_name and m_name.group(1) != "[name]":
        meta["job_name"] = m_name.group(1).strip()
    m_folder = re.search(r"^\s*(?:-\s*)?training_folder:\s*['\"]?([^'\"\n#]+?)['\"]?\s*$", raw, re.MULTILINE)
    if m_folder:
        meta["training_folder"] = m_folder.group(1).strip()
    m_steps = re.search(r"^\s+steps:\s*(\d+)\s*$", raw, re.MULTILINE)
    if m_steps:
        meta["steps"] = int(m_steps.group(1))
    return meta


def start_live_dashboard(
    *,
    log_path: str,
    out_root: str,
    total_steps: int,
    job_name: str,
    dashboard_script: str,
    port: int,
    enable_tunnel: bool = True,
) -> tuple[Optional[subprocess.Popen], Optional[subprocess.Popen], Optional[str]]:
    """Launch train_dashboard.py + optional cloudflared quick tunnel."""
    if not os.path.isfile(dashboard_script):
        try:
            urllib.request.urlretrieve(DASHBOARD_RAW_URL, dashboard_script)
        except Exception as exc:
            print(f"⚠️ Could not fetch train_dashboard.py (training continues): {exc}", flush=True)
            return None, None, None

    token = secrets.token_hex(16)
    subprocess.run(["pkill", "-f", "train_dashboard.py"], check=False)
    subprocess.run(["pkill", "-f", f"cloudflared.*{port}"], check=False)
    time.sleep(0.3)

    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    Path(log_path).touch(exist_ok=True)

    dash_cmd = [
        sys.executable,
        dashboard_script,
        "--log",
        log_path,
        "--out-dir",
        out_root,
        "--total-steps",
        str(total_steps),
        "--port",
        str(port),
        "--token",
        token,
        "--title",
        f"{job_name} 训练实时看板",
    ]
    dash_log = open("/tmp/train_dashboard.log", "w", encoding="utf-8")
    dash_proc = subprocess.Popen(dash_cmd, stdout=dash_log, stderr=subprocess.STDOUT)

    ready = False
    for _ in range(25):
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/status?token={token}", timeout=1.5
            ) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.3)

    if not ready:
        print("⚠️ Dashboard startup timed out (training continues).", flush=True)
        return dash_proc, None, None

    if not enable_tunnel:
        url = f"http://127.0.0.1:{port}/?token={token}"
        print(f"📊 Live training dashboard (local): {url}", flush=True)
        return dash_proc, None, url

    cf_bin = shutil.which("cloudflared") or "/usr/local/bin/cloudflared"
    if not os.path.exists(cf_bin):
        try:
            urllib.request.urlretrieve(
                "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
                cf_bin,
            )
            os.chmod(cf_bin, 0o755)
        except Exception as exc:
            print(f"⚠️ cloudflared download failed (dashboard local on {port}): {exc}", flush=True)
            return dash_proc, None, f"http://127.0.0.1:{port}/?token={token}"

    cf_log_path = "/tmp/cloudflared_train_dash.log"
    cf_log = open(cf_log_path, "w", encoding="utf-8")
    cf_proc = subprocess.Popen(
        [cf_bin, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
        stdout=cf_log,
        stderr=subprocess.STDOUT,
    )

    dash_url = None
    for _ in range(40):
        time.sleep(0.5)
        txt = Path(cf_log_path).read_text(encoding="utf-8", errors="replace")
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", txt)
        if m:
            dash_url = f"{m.group(0)}/?token={token}"
            break

    if dash_url:
        print("=" * 68, flush=True)
        print(f"📊 Live training dashboard: {dash_url}", flush=True)
        print("=" * 68, flush=True)
    else:
        print("⚠️ Could not obtain cloudflared URL (training continues).", flush=True)

    return dash_proc, cf_proc, dash_url


def run_foreground_training(
    cmd: list[str],
    *,
    cwd: str,
    log_path: str,
    env: Optional[dict[str, str]] = None,
    quiet_status_interval: float = 30.0,
) -> int:
    """Run training command in the foreground, teeing to log_path with quiet-phase progress pings.

    Keeping stdout active during long silent phases (e.g., loading 26 GB weights
    or generating 25-step samples) ensures both the Jupyter kernel and `colab exec`
    websocket stay alive strictly while the training process is genuinely running.
    """
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None

    state_lock = threading.Lock()
    last_output_mono = [time.monotonic()]
    started_mono = time.monotonic()
    stop_monitor = threading.Event()

    def _quiet_monitor() -> None:
        while not stop_monitor.wait(timeout=max(1.0, min(quiet_status_interval, 5.0))):
            if proc.poll() is not None:
                return
            now = time.monotonic()
            with state_lock:
                silent_for = now - last_output_mono[0]
            if silent_for >= quiet_status_interval:
                elapsed_min = (now - started_mono) / 60.0
                print(
                    f"[runner] training process PID={proc.pid} still active "
                    f"(elapsed {elapsed_min:.1f} min)...",
                    flush=True,
                )
                with state_lock:
                    last_output_mono[0] = now

    mon_thread = threading.Thread(target=_quiet_monitor, daemon=True)
    mon_thread.start()

    try:
        with open(log_path, "w", encoding="utf-8") as log_f:
            for line in proc.stdout:
                log_f.write(line)
                log_f.flush()
                sys.stdout.write(line)
                sys.stdout.flush()
                with state_lock:
                    last_output_mono[0] = time.monotonic()
        return proc.wait()
    except KeyboardInterrupt:
        print("\n🛑 Interrupted; terminating training process...", flush=True)
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        return 130
    finally:
        stop_monitor.set()
        mon_thread.join(timeout=2.0)
        if proc.stdout is not None:
            proc.stdout.close()


def _terminate_proc(proc: Optional[subprocess.Popen]) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def main() -> int:
    ai_toolkit_dir = os.environ.get("AI_TOOLKIT_DIR", "/content/ai-toolkit")
    config_path = Path(os.environ.get("TRAIN_CONFIG", "/content/krea2_train_config.yaml"))
    if not config_path.is_file():
        print(f"❌ Training config not found: {config_path}", file=sys.stderr, flush=True)
        return 2

    meta = parse_config_metadata(config_path)
    log_path = os.environ.get("TRAIN_LOG_PATH", "/content/train_live.log")
    out_root = os.environ.get("TRAIN_OUT_ROOT", meta["training_folder"])
    total_steps = int(os.environ.get("TRAIN_TOTAL_STEPS", str(meta["steps"])))
    job_name = os.environ.get("TRAIN_JOB_NAME", meta["job_name"])
    enable_dashboard = os.environ.get("ENABLE_LIVE_DASHBOARD", "1").lower() not in ("0", "false", "no")
    enable_tunnel = os.environ.get("ENABLE_DASHBOARD_TUNNEL", "1").lower() not in ("0", "false", "no")
    dashboard_script = os.environ.get("DASHBOARD_SCRIPT", "/content/train_dashboard.py")
    dashboard_port = int(os.environ.get("DASHBOARD_PORT", "8766"))
    quiet_interval = float(os.environ.get("QUIET_STATUS_INTERVAL", "30"))
    auto_unassign = os.environ.get("AUTO_UNASSIGN", "0").lower() in ("1", "true", "yes")

    # Stop any leftover detached trainer before starting a clean foreground run.
    subprocess.run(["pkill", "-f", "ai-toolkit/run.py"], check=False)
    time.sleep(0.5)

    dash_proc = None
    cf_proc = None
    if enable_dashboard:
        dash_proc, cf_proc, _ = start_live_dashboard(
            log_path=log_path,
            out_root=out_root,
            total_steps=total_steps,
            job_name=job_name,
            dashboard_script=dashboard_script,
            port=dashboard_port,
            enable_tunnel=enable_tunnel,
        )

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    cmd = [sys.executable, os.path.join(ai_toolkit_dir, "run.py"), str(config_path)]
    print(f"🚀 Foreground training started (kernel stays BUSY until completion): {' '.join(cmd)}", flush=True)

    ret = 1
    try:
        ret = run_foreground_training(
            cmd,
            cwd=ai_toolkit_dir,
            log_path=log_path,
            env=env,
            quiet_status_interval=quiet_interval,
        )
    finally:
        _terminate_proc(cf_proc)
        _terminate_proc(dash_proc)

    if ret == 0:
        print("🎉 Training completed cleanly.", flush=True)
        if auto_unassign:
            print("🔌 AUTO_UNASSIGN=1 enabled; releasing Colab runtime...", flush=True)
            try:
                from google.colab import runtime  # type: ignore

                runtime.unassign()
            except Exception as exc:
                print(f"⚠️ runtime.unassign() skipped: {exc}", flush=True)
    else:
        print(f"❌ Training exited with code {ret}.", file=sys.stderr, flush=True)

    return ret


if __name__ == "__main__":
    raise SystemExit(main())

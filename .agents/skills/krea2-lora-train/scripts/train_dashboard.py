#!/usr/bin/env python3
"""Zero-dependency two-column live web dashboard for ostris/ai-toolkit LoRA training.

Left column: step progress bar, loss/rate/GPU KPIs, saved checkpoints, and sample gallery.
Right column: sticky full-height rolling training log.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

STEP_RE = re.compile(
    r"(?P<pct>\d+)%\|[^|]*\|\s*(?P<cur>\d+)/(?P<tot>\d+)\s*\[(?P<elapsed>[^<]+)<(?P<eta>[^,\]]+),\s*(?P<rate>[^,\]]+)"
)
LOSS_RE = re.compile(r"loss:\s*([0-9.eE+-]+)")
LR_RE = re.compile(r"lr:\s*([0-9.eE+-]+)")
SAMPLE_STEP_RE = re.compile(r"_(\d{6,9})_(\d+)\.(png|jpg|jpeg|webp)$", re.IGNORECASE)

HTML_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Krea 2 LoRA 训练实时看板</title>
<style>
  :root {
    --bg: #0d1017; --card: #161b26; --border: #262e40;
    --text: #eef2fa; --muted: #94a3b8; --accent: #ff2e7e; --ok: #22c55e; --warn: #f59e0b; --err: #ef4444;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); padding: 20px; }
  .wrap { max-width: 1560px; margin: 0 auto; }
  h1 { margin: 0 0 14px; font-size: 21px; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .badge { font-size: 12px; padding: 3px 10px; border-radius: 999px; border: 1px solid rgba(255,46,126,.4); background: rgba(255,46,126,.15); color: #ff7ab0; }
  .badge.ok { border-color: rgba(34,197,94,.45); background: rgba(34,197,94,.14); color: #4ade80; }
  .badge.err { border-color: rgba(239,68,68,.5); background: rgba(239,68,68,.15); color: #f87171; }
  .layout { display: grid; grid-template-columns: minmax(0, 1fr) 440px; gap: 16px; align-items: start; }
  .left-col { min-width: 0; }
  .right-col { position: sticky; top: 20px; }
  .panel { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px 20px; margin-bottom: 16px; }
  .log-panel { margin-bottom: 0; display: flex; flex-direction: column; height: calc(100vh - 82px); min-height: 460px; }
  .row { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-top: 14px; }
  .kpi { background: #111520; border: 1px solid #202737; border-radius: 10px; padding: 12px 14px; }
  .kpi-label { font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  .kpi-val { font-size: 19px; font-weight: 700; letter-spacing: -.3px; }
  .bar-head { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; gap: 12px; flex-wrap: wrap; }
  .big-step { font-size: 30px; font-weight: 700; }
  .muted { color: var(--muted); font-size: 13px; }
  .bar-bg { width: 100%; height: 14px; background: #222838; border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #ff2e7e, #ff7eb3); border-radius: 999px; transition: width .35s ease; }
  .sec-title { font-size: 15px; font-weight: 600; margin: 0 0 12px; display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  .ckpts { display: flex; flex-wrap: wrap; gap: 8px; }
  .ckpt-pill { font-size: 12px; padding: 5px 10px; border-radius: 8px; background: #111520; border: 1px solid #273147; color: #dbe5f7; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .step-group { margin-bottom: 16px; }
  .step-group h3 { margin: 0 0 8px; font-size: 14px; color: #ff8bbd; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: 12px; }
  .img-card { background: #111520; border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
  .img-card img { width: 100%; aspect-ratio: 1 / 1; object-fit: cover; display: block; }
  .img-cap { padding: 7px 10px; font-size: 12px; color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  pre { margin: 0; flex: 1; background: #0a0d13; border: 1px solid #1e2536; border-radius: 10px; padding: 12px 14px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; line-height: 1.55; color: #cbd5e1; overflow: auto; white-space: pre-wrap; word-break: break-all; }
  @media (max-width: 1060px) {
    .layout { grid-template-columns: 1fr; }
    .right-col { position: static; }
    .log-panel { height: 420px; min-height: 320px; }
  }
</style>
</head>
<body>
<div class="wrap">
  <h1>🔥 <span id="dashTitle">Krea 2 LoRA 训练实时看板</span> <span id="stateBadge" class="badge">连接中...</span></h1>

  <div class="layout">
    <div class="left-col">
      <div class="panel">
        <div class="bar-head">
          <div class="big-step"><span id="curStep">0</span> / <span id="totStep">1000</span> <span id="pctText" class="muted">(0%)</span></div>
          <div class="muted" id="stageText">正在读取训练状态...</div>
        </div>
        <div class="bar-bg"><div class="bar-fill" id="barFill"></div></div>
        <div class="row">
          <div class="kpi"><div class="kpi-label">当前 Loss</div><div class="kpi-val" id="lossVal">--</div></div>
          <div class="kpi"><div class="kpi-label">单步速度 / ETA</div><div class="kpi-val" id="rateVal">--</div></div>
          <div class="kpi"><div class="kpi-label">GPU 利用率</div><div class="kpi-val" id="gpuUtil">--</div></div>
          <div class="kpi"><div class="kpi-label">显存占用</div><div class="kpi-val" id="gpuMem">--</div></div>
          <div class="kpi"><div class="kpi-label">已存权重</div><div class="kpi-val" id="ckptCount">0</div></div>
        </div>
      </div>

      <div class="panel">
        <div class="sec-title"><span>💾 已落盘权重文件</span><span class="muted" id="updatedAt">--</span></div>
        <div class="ckpts" id="ckptList"><span class="muted">等待首个权重落盘...</span></div>
      </div>

      <div class="panel">
        <div class="sec-title"><span>🖼️ 阶段预览图对比（点击放大原图）</span><span class="muted" id="sampleCount">0 张</span></div>
        <div id="samplesWrap"><div class="muted">等待首个阶段生成预览图...</div></div>
      </div>
    </div>

    <div class="right-col">
      <div class="panel log-panel">
        <div class="sec-title"><span>📜 实时训练日志</span><span class="muted">每 3 秒自动刷新</span></div>
        <pre id="logBox">加载中...</pre>
      </div>
    </div>
  </div>
</div>
<script>
const params = new URLSearchParams(location.search);
const token = params.get('token') || '';
const q = token ? `?token=${encodeURIComponent(token)}` : '';

async function refresh() {
  try {
    const res = await fetch('/api/status' + q, { cache: 'no-store' });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const d = await res.json();

    if (d.title) document.getElementById('dashTitle').textContent = d.title;
    document.getElementById('curStep').textContent = d.current_step;
    document.getElementById('totStep').textContent = d.total_steps;
    const pct = d.total_steps ? Math.min(100, Math.round((d.current_step / d.total_steps) * 100)) : 0;
    document.getElementById('pctText').textContent = `(${pct}%)`;
    document.getElementById('barFill').style.width = `${pct}%`;

    const badge = document.getElementById('stateBadge');
    badge.className = 'badge' + (d.done ? ' ok' : (!d.alive ? ' err' : ''));
    badge.textContent = d.status_label;

    document.getElementById('stageText').textContent = d.stage_hint;
    document.getElementById('lossVal').textContent = d.loss || '--';
    document.getElementById('rateVal').textContent = d.rate ? `${d.rate} · 剩 ${d.eta || '--'}` : '--';
    document.getElementById('gpuUtil').textContent = d.gpu_util != null ? `${d.gpu_util}%` : '--';
    document.getElementById('gpuMem').textContent = d.gpu_mem || '--';
    document.getElementById('ckptCount').textContent = d.checkpoints.length;
    document.getElementById('updatedAt').textContent = '刷新: ' + d.server_time;

    const ckptEl = document.getElementById('ckptList');
    if (d.checkpoints.length) {
      ckptEl.innerHTML = d.checkpoints.map(c => `<span class="ckpt-pill">${c.name} (${c.size_mb} MB)</span>`).join('');
    } else {
      ckptEl.innerHTML = '<span class="muted">等待首个权重落盘...</span>';
    }

    const totalSamples = d.sample_groups.reduce((a, g) => a + g.images.length, 0);
    document.getElementById('sampleCount').textContent = `${totalSamples} 张`;
    const sw = document.getElementById('samplesWrap');
    if (d.sample_groups.length) {
      sw.innerHTML = d.sample_groups.map(g => `
        <div class="step-group">
          <h3>Step ${g.step} 预览图（${g.images.length} 张）</h3>
          <div class="grid">
            ${g.images.map(im => `
              <div class="img-card">
                <a href="${im.url}" target="_blank"><img src="${im.url}" loading="lazy" /></a>
                <div class="img-cap" title="${im.name}">${im.name}</div>
              </div>
            `).join('')}
          </div>
        </div>
      `).join('');
    } else {
      sw.innerHTML = '<div class="muted">等待首个阶段生成预览图...</div>';
    }

    const logBox = document.getElementById('logBox');
    const atBottom = logBox.scrollHeight - logBox.scrollTop - logBox.clientHeight < 40;
    logBox.textContent = d.log_tail || '(日志暂为空)';
    if (atBottom) logBox.scrollTop = logBox.scrollHeight;
  } catch (e) {
    document.getElementById('stageText').textContent = '刷新失败: ' + e;
  }
}
refresh();
setInterval(refresh, 3000);
</script>
</body>
</html>
"""


def get_gpu_stats() -> tuple[int | None, str | None]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip()
        util, used, total = [x.strip() for x in out.splitlines()[0].split(",")]
        return int(util), f"{float(used)/1024:.1f} / {float(total)/1024:.1f} GB"
    except Exception:
        return None, None


def is_training_alive(process_pattern: str = "ai-toolkit/run.py") -> bool:
    try:
        res = subprocess.run(
            ["pgrep", "-f", process_pattern],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


def scan_outputs(out_root: Path, token: str = "") -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ckpts: list[dict[str, Any]] = []
    sample_map: dict[int, list[dict[str, str]]] = {}
    if not out_root.exists():
        return ckpts, []

    for p in sorted(out_root.rglob("*.safetensors")):
        ckpts.append(
            {
                "name": p.name,
                "size_mb": round(p.stat().st_size / (1024 * 1024), 1),
            }
        )

    for p in sorted(out_root.rglob("*")):
        if not p.is_file() or p.parent.name != "samples":
            continue
        if p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            continue
        m = SAMPLE_STEP_RE.search(p.name)
        step = int(m.group(1)) if m else 0
        rel = p.relative_to(out_root).as_posix()
        tok_q = f"?token={token}" if token else ""
        sample_map.setdefault(step, []).append(
            {
                "name": p.name,
                "url": f"/sample/{rel}{tok_q}",
            }
        )

    groups = [
        {"step": step, "images": imgs}
        for step, imgs in sorted(sample_map.items(), key=lambda kv: kv[0], reverse=True)
    ]
    return ckpts, groups


def parse_log_metrics(
    raw_text: str,
    default_total_steps: int,
) -> dict[str, Any]:
    cleaned_lines = [
        ln.strip() for ln in raw_text.replace("\r", "\n").splitlines() if ln.strip()
    ]
    current_step = 0
    total_steps = default_total_steps
    rate: str | None = None
    eta: str | None = None
    loss: str | None = None
    lr: str | None = None

    for ln in reversed(cleaned_lines[-300:]):
        if current_step == 0:
            m = STEP_RE.search(ln)
            if m and int(m.group("tot")) >= 50:
                current_step = int(m.group("cur"))
                total_steps = int(m.group("tot"))
                eta = m.group("eta").strip()
                rate = m.group("rate").strip()
        if loss is None:
            ml = LOSS_RE.search(ln)
            if ml:
                loss = ml.group(1)
        if lr is None:
            mlr = LR_RE.search(ln)
            if mlr:
                lr = mlr.group(1)
        if current_step > 0 and loss is not None:
            break

    return {
        "cleaned_lines": cleaned_lines,
        "current_step": current_step,
        "total_steps": total_steps,
        "rate": rate,
        "eta": eta,
        "loss": loss,
        "lr": lr,
    }


class TrainDashboardState:
    def __init__(
        self,
        log_path: Path,
        out_root: Path,
        *,
        total_steps: int = 1000,
        token: str = "",
        title: str = "Krea 2 LoRA 训练实时看板",
        process_pattern: str = "ai-toolkit/run.py",
    ) -> None:
        self.log_path = log_path
        self.out_root = out_root
        self.total_steps = total_steps
        self.token = token
        self.title = title
        self.process_pattern = process_pattern

    def snapshot(self) -> dict[str, Any]:
        alive = is_training_alive(self.process_pattern)
        gpu_util, gpu_mem = get_gpu_stats()
        ckpts, sample_groups = scan_outputs(self.out_root, token=self.token)

        raw_text = ""
        if self.log_path.is_file():
            try:
                raw_text = self.log_path.read_text(encoding="utf-8", errors="replace")
            except Exception:
                raw_text = ""

        parsed = parse_log_metrics(raw_text, self.total_steps)
        cleaned_lines = parsed["cleaned_lines"]
        current_step = parsed["current_step"]
        total_steps = parsed["total_steps"]

        done = (current_step >= total_steps and total_steps > 0 and not alive) or any(
            "Job complete" in ln or "Done!" in ln for ln in cleaned_lines[-20:]
        )

        last_line = cleaned_lines[-1] if cleaned_lines else ""
        if done:
            status_label = "训练已完成 ✅"
            stage_hint = f"已完成 {total_steps} 步训练，所有权重已保存到输出目录。"
        elif not alive:
            status_label = "进程已停止 ⚠️"
            stage_hint = f"训练进程当前未运行，最后日志：{last_line[:100]}"
        elif current_step > 0:
            if "Generating Images" in last_line or "sample" in last_line.lower():
                status_label = f"生成预览图中（Step {current_step}）"
                stage_hint = "正在输出本阶段预览图..."
            else:
                status_label = f"训练中（Step {current_step}/{total_steps}）"
                stage_hint = f"lr={parsed['lr'] or '--'} | 实时进度推进中，按设定间隔落盘权重与预览图"
        else:
            status_label = "初始化加载模型中..."
            stage_hint = f"当前阶段：{last_line[:110] or '正在加载 Krea 2 底模与量化...'}"

        return {
            "title": self.title,
            "alive": alive,
            "done": done,
            "status_label": status_label,
            "stage_hint": stage_hint,
            "current_step": current_step,
            "total_steps": total_steps,
            "loss": parsed["loss"],
            "lr": parsed["lr"],
            "rate": parsed["rate"],
            "eta": parsed["eta"],
            "gpu_util": gpu_util,
            "gpu_mem": gpu_mem,
            "checkpoints": ckpts,
            "sample_groups": sample_groups,
            "log_tail": "\n".join(cleaned_lines[-80:]),
            "server_time": time.strftime("%H:%M:%S"),
        }


def make_handler(state: TrainDashboardState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _authorized(self) -> bool:
            if not state.token:
                return True
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            return qs.get("token", [""])[0] == state.token

        def do_GET(self) -> None:
            if not self._authorized():
                self.send_error(403, "Invalid or missing token")
                return

            path = unquote(urlparse(self.path).path)
            if path in ("/", "/index.html"):
                data = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if path == "/api/status":
                payload = json.dumps(state.snapshot(), ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if path.startswith("/sample/"):
                rel = path[len("/sample/") :]
                target = (state.out_root / rel).resolve()
                if (
                    str(target).startswith(str(state.out_root.resolve()))
                    and target.is_file()
                    and target.parent.name == "samples"
                ):
                    data = target.read_bytes()
                    ctype = mimetypes.guess_type(str(target))[0] or "image/png"
                    self.send_response(200)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

            self.send_error(404)

    return Handler


def start_background_dashboard(
    state: TrainDashboardState,
    *,
    port: int = 8766,
) -> tuple[ThreadingHTTPServer, int]:
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(state))
    actual_port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, actual_port


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Two-column live training dashboard for Krea 2 LoRA.")
    parser.add_argument(
        "--log",
        default=os.environ.get("TRAIN_LOG_PATH", "/content/train_live.log"),
        help="Path to ai-toolkit training log file",
    )
    parser.add_argument(
        "--out-dir",
        default=os.environ.get("TRAIN_OUT_ROOT", "/content/drive/MyDrive/ComfyUI_Krea2/train_output"),
        help="Training output root containing checkpoints and samples/",
    )
    parser.add_argument(
        "--total-steps",
        type=int,
        default=int(os.environ.get("TRAIN_TOTAL_STEPS", "1000")),
        help="Total configured training steps",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("DASHBOARD_TOKEN", ""),
        help="Optional query token for access protection",
    )
    parser.add_argument(
        "--title",
        default=os.environ.get("DASHBOARD_TITLE", "Krea 2 LoRA 训练实时看板"),
        help="Dashboard header title",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("DASHBOARD_PORT", "8766")),
        help="Listen port on 127.0.0.1 (default: 8766)",
    )
    args = parser.parse_args(argv)

    state = TrainDashboardState(
        Path(args.log),
        Path(args.out_dir),
        total_steps=args.total_steps,
        token=args.token,
        title=args.title,
    )
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    print(f"Training dashboard listening on 127.0.0.1:{srv.server_address[1]}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

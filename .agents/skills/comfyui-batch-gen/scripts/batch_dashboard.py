#!/usr/bin/env python3
"""Zero-dependency live two-column progress dashboard for comfyui-batch-gen jobs.

Left column: progress bar, KPI metrics, and live auto-updating image grid.
Right column: sticky live run log (auto-follows tail unless scrolled up).
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

HTML_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>ComfyUI 批量出图实时看板</title>
<style>
  :root {
    --bg: #0d1017; --card: #161b26; --border: #262e40;
    --text: #eef2fa; --muted: #94a3b8; --accent: #ff2e7e; --ok: #22c55e; --err: #ef4444;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); padding: 20px; }
  .wrap { max-width: 1560px; margin: 0 auto; }
  h1 { margin: 0 0 14px; font-size: 21px; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .badge { font-size: 12px; padding: 3px 10px; border-radius: 999px; background: rgba(255,46,126,.16); color: #ff7ab0; border: 1px solid rgba(255,46,126,.38); }
  .badge.ok { background: rgba(34,197,94,.15); color: #4ade80; border-color: rgba(34,197,94,.45); }
  .layout { display: grid; grid-template-columns: minmax(0, 1fr) 420px; gap: 16px; align-items: start; }
  .left-col { min-width: 0; }
  .right-col { position: sticky; top: 20px; }
  .panel { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px 20px; margin-bottom: 16px; }
  .log-panel { margin-bottom: 0; display: flex; flex-direction: column; height: calc(100vh - 82px); min-height: 440px; }
  .bar-head { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; gap: 12px; flex-wrap: wrap; }
  .big { font-size: 28px; font-weight: 700; letter-spacing: -.4px; }
  .muted { color: var(--muted); font-size: 13px; }
  .bar-bg { width: 100%; height: 14px; background: #222838; border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #ff2e7e, #ff7eb3); border-radius: 999px; transition: width .35s ease; }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 10px; margin-top: 14px; }
  .kpi { background: #111520; border: 1px solid #202737; border-radius: 10px; padding: 10px 12px; }
  .kpi-label { font-size: 12px; color: var(--muted); margin-bottom: 3px; }
  .kpi-val { font-size: 18px; font-weight: 700; }
  .sec-title { font-size: 15px; font-weight: 600; margin: 0 0 12px; display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(195px, 1fr)); gap: 12px; }
  .card { background: #111520; border: 1px solid var(--border); border-radius: 11px; overflow: hidden; display: flex; flex-direction: column; }
  .card.done { border-color: rgba(34,197,94,.42); }
  .card.running { border-color: rgba(255,46,126,.72); box-shadow: 0 0 0 1px rgba(255,46,126,.35); }
  .card.failed { border-color: rgba(239,68,68,.6); }
  .thumb { aspect-ratio: 4 / 3; background: #0d1018; display: flex; align-items: center; justify-content: center; overflow: hidden; }
  .thumb img { width: 100%; height: 100%; object-fit: cover; display: block; cursor: zoom-in; }
  .placeholder { color: var(--muted); font-size: 12.5px; text-align: center; padding: 12px; }
  .meta { padding: 9px 11px; font-size: 12px; display: flex; justify-content: space-between; align-items: center; gap: 6px; }
  .slug { font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .pill { font-size: 11px; padding: 2px 7px; border-radius: 999px; flex-shrink: 0; }
  .pill.done { background: rgba(34,197,94,.16); color: #4ade80; }
  .pill.running { background: rgba(255,46,126,.2); color: #ff7eb3; }
  .pill.pending { background: rgba(148,163,184,.15); color: var(--muted); }
  .pill.failed { background: rgba(239,68,68,.2); color: #f87171; }
  pre { margin: 0; flex: 1; background: #0a0d13; border: 1px solid #1e2536; border-radius: 10px; padding: 12px 14px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; line-height: 1.55; color: #cbd5e1; overflow: auto; white-space: pre-wrap; word-break: break-all; }
  @media (max-width: 1060px) {
    .layout { grid-template-columns: 1fr; }
    .right-col { position: static; }
    .log-panel { height: 360px; min-height: 280px; }
  }
</style>
</head>
<body>
<div class="wrap">
  <h1>🎨 <span id="jobName">ComfyUI 批量出图实时看板</span> <span id="stateBadge" class="badge">连接中...</span></h1>
  <div class="layout">
    <div class="left-col">
      <div class="panel">
        <div class="bar-head">
          <div class="big"><span id="doneCount">0</span> / <span id="totalCount">0</span> <span id="pctText" class="muted">(0%)</span></div>
          <div class="muted" id="currentText">正在加载状态...</div>
        </div>
        <div class="bar-bg"><div class="bar-fill" id="barFill"></div></div>
        <div class="kpis">
          <div class="kpi"><div class="kpi-label">成功 / 失败</div><div class="kpi-val" id="okFail">0 / 0</div></div>
          <div class="kpi"><div class="kpi-label">平均耗时</div><div class="kpi-val" id="avgVal">--</div></div>
          <div class="kpi"><div class="kpi-label">预计剩余</div><div class="kpi-val" id="etaVal">--</div></div>
          <div class="kpi"><div class="kpi-label">远端队列</div><div class="kpi-val" id="queueVal">--</div></div>
        </div>
      </div>

      <div class="panel">
        <div class="sec-title"><span>🖼️ 实时生成画廊（点击看原图）</span><span class="muted" id="updatedAt">--</span></div>
        <div class="grid" id="grid"></div>
      </div>
    </div>

    <div class="right-col">
      <div class="panel log-panel">
        <div class="sec-title"><span>📜 实时运行日志</span><span class="muted">每 2.5 秒刷新</span></div>
        <pre id="logBox">等待日志输出...</pre>
      </div>
    </div>
  </div>
</div>
<script>
async function refresh() {
  try {
    const res = await fetch('/api/progress', { cache: 'no-store' });
    const d = await res.json();
    document.getElementById('jobName').textContent = d.job_name || 'ComfyUI 批量出图实时看板';
    document.getElementById('doneCount').textContent = d.completed;
    document.getElementById('totalCount').textContent = d.total;
    const pct = d.total ? Math.min(100, Math.round((d.completed / d.total) * 100)) : 0;
    document.getElementById('pctText').textContent = `(${pct}%)`;
    document.getElementById('barFill').style.width = `${pct}%`;

    const badge = document.getElementById('stateBadge');
    const allDone = d.completed >= d.total && d.total > 0;
    badge.className = 'badge' + (allDone ? ' ok' : '');
    if (allDone) {
      badge.textContent = d.failed > 0 ? `已结束（失败 ${d.failed}）` : '全部完成 ✅';
    } else if (d.queue_running > 0) {
      badge.textContent = `渲染中（第 ${d.completed + 1} 张）`;
    } else {
      badge.textContent = `进行中（${d.completed}/${d.total}）`;
    }

    document.getElementById('okFail').textContent = `${d.succeeded} / ${d.failed}`;
    document.getElementById('avgVal').textContent = d.avg_seconds != null ? `${d.avg_seconds.toFixed(1)}s/张` : '首张加载中';
    document.getElementById('etaVal').textContent = d.eta_seconds != null ? `${Math.ceil(d.eta_seconds / 60)} 分钟` : '--';
    document.getElementById('queueVal').textContent = d.queue_running != null ? `运行 ${d.queue_running}` : '--';
    document.getElementById('currentText').textContent = d.current_hint;
    document.getElementById('updatedAt').textContent = '刷新: ' + d.server_time;

    const labelMap = { done: '已完成', running: '生成中...', pending: '排队中', failed: '失败' };
    document.getElementById('grid').innerHTML = d.items.map((it, idx) => {
      const thumb = it.image_url
        ? `<a href="${it.image_url}" target="_blank" style="width:100%;height:100%;display:block"><img src="${it.image_url}" loading="lazy" /></a>`
        : `<div class="placeholder">#${idx + 1} · ${it.width}×${it.height}<br/>${labelMap[it.status] || it.status}</div>`;
      const dur = it.elapsed ? ` (${it.elapsed.toFixed(1)}s)` : '';
      return `
        <div class="card ${it.status}">
          <div class="thumb">${thumb}</div>
          <div class="meta">
            <span class="slug" title="${it.slug}">${idx + 1}. ${it.slug}${dur}</span>
            <span class="pill ${it.status}">${labelMap[it.status] || it.status}</span>
          </div>
        </div>`;
    }).join('');

    const logBox = document.getElementById('logBox');
    const atBottom = logBox.scrollHeight - logBox.scrollTop - logBox.clientHeight < 40;
    logBox.textContent = d.log_tail || '(暂无日志)';
    if (atBottom) logBox.scrollTop = logBox.scrollHeight;
  } catch (e) {
    document.getElementById('currentText').textContent = '拉取进度失败: ' + e;
  }
}
refresh();
setInterval(refresh, 2500);
</script>
</body>
</html>
"""


class BatchDashboardState:
    """Reads manifest, ledger, images, and optional remote queue without blocking HTTP requests."""

    def __init__(
        self,
        manifest_path: Path,
        out_dir: Path,
        server_url: str = "",
        log_path: Path | None = None,
    ) -> None:
        self.manifest_path = manifest_path.resolve()
        self.out_dir = out_dir.resolve()
        self.images_dir = self.out_dir / "images"
        self.results_path = self.out_dir / "results.jsonl"
        self.log_path = (log_path or (self.out_dir / "run.log")).resolve()
        self.server_url = server_url.strip().rstrip("/")
        self._queue_running: int | None = None
        self._stop_event = threading.Event()
        self._poller: threading.Thread | None = None

    def start_queue_poller(self) -> None:
        if not self.server_url or self._poller is not None:
            return

        def _poll() -> None:
            while not self._stop_event.is_set():
                try:
                    req = urllib.request.Request(f"{self.server_url}/queue")
                    with urllib.request.urlopen(req, timeout=4.0) as resp:
                        q = json.loads(resp.read().decode("utf-8"))
                        self._queue_running = len(q.get("queue_running") or [])
                except Exception:
                    pass
                self._stop_event.wait(4.0)

        self._poller = threading.Thread(target=_poll, daemon=True)
        self._poller.start()

    def stop(self) -> None:
        self._stop_event.set()

    def _expand_manifest_items(self) -> tuple[str, list[dict[str, Any]]]:
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        defaults = manifest.get("defaults") or {}
        raw_items = manifest.get("prompts") or manifest.get("items") or []
        expanded: list[dict[str, Any]] = []
        for idx, entry in enumerate(raw_items, start=1):
            base_slug = str(entry.get("slug") or f"img_{idx:03d}").strip()
            w = int(entry.get("width", defaults.get("width", 1024)))
            h = int(entry.get("height", defaults.get("height", 1024)))
            variants = int(entry.get("variants", defaults.get("variants", 1)))
            for v in range(max(1, variants)):
                slug = f"{base_slug}_v{v + 1}" if variants > 1 else base_slug
                expanded.append({"slug": slug, "width": w, "height": h})
        return str(manifest.get("job_name") or self.manifest_path.stem), expanded

    def _read_log_tail(self, records: list[dict[str, Any]]) -> str:
        if self.log_path.is_file():
            try:
                lines = [
                    ln.rstrip()
                    for ln in self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    if ln.strip()
                ]
                if lines:
                    return "\n".join(lines[-80:])
            except Exception:
                pass
        # Fallback: synthesize clean event log from results.jsonl
        synth = []
        for rec in records[-40:]:
            st = rec.get("status", "")
            slug = rec.get("slug", "?")
            if st == "ok":
                el = rec.get("elapsed_s")
                dur = f" ({el:.1f}s)" if isinstance(el, (int, float)) else ""
                synth.append(f"✅ {slug}{dur}")
            elif st == "skipped":
                synth.append(f"⏭️ {slug} (skipped existing)")
            elif st == "failed":
                synth.append(f"❌ {slug}: {rec.get('error', 'failed')}")
        return "\n".join(synth) if synth else "等待首张任务启动..."

    def snapshot(self) -> dict[str, Any]:
        job_name, entries = self._expand_manifest_items()

        records: list[dict[str, Any]] = []
        results_by_slug: dict[str, dict[str, Any]] = {}
        if self.results_path.is_file():
            for line in self.results_path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    records.append(rec)
                    if "slug" in rec:
                        results_by_slug[rec["slug"]] = rec
                except json.JSONDecodeError:
                    pass

        items = []
        succeeded = 0
        failed = 0
        durations: list[float] = []
        first_pending_idx: int | None = None

        for idx, entry in enumerate(entries):
            slug = entry["slug"]
            rec = results_by_slug.get(slug)
            img_file = None
            for ext in (".png", ".jpg", ".jpeg", ".webp"):
                cand = self.images_dir / f"{slug}{ext}"
                if cand.is_file():
                    img_file = cand
                    break

            if img_file is not None:
                status = "done"
                succeeded += 1
                elapsed = (rec.get("elapsed_s") if rec else None) or (rec.get("elapsed_sec") if rec else None)
                if isinstance(elapsed, (int, float)) and elapsed > 0:
                    durations.append(float(elapsed))
                image_url = f"/images/{img_file.name}"
            elif rec and rec.get("status") == "failed":
                status = "failed"
                failed += 1
                elapsed = rec.get("elapsed_s") or rec.get("elapsed_sec")
                image_url = None
            else:
                status = "pending"
                elapsed = None
                image_url = None
                if first_pending_idx is None:
                    first_pending_idx = idx

            items.append(
                {
                    "slug": slug,
                    "width": entry["width"],
                    "height": entry["height"],
                    "status": status,
                    "elapsed": elapsed,
                    "image_url": image_url,
                }
            )

        q_run = self._queue_running or 0
        if first_pending_idx is not None and (q_run > 0 or succeeded > 0):
            items[first_pending_idx]["status"] = "running"

        completed = succeeded + failed
        total = len(items)
        steady = durations[1:] if len(durations) >= 2 else durations
        avg_seconds = (sum(steady) / len(steady)) if steady else None
        remaining = max(0, total - completed)
        eta_seconds = (avg_seconds * remaining) if (avg_seconds is not None and remaining > 0) else None

        if completed >= total and total > 0:
            hint = f"全部 {total} 张已完成！点击任意图片可看原图。"
        elif first_pending_idx is not None:
            cur = items[first_pending_idx]
            hint = (
                f"正在处理第 {first_pending_idx + 1} / {total} 张 "
                f"[{cur['slug']}]（{cur['width']}×{cur['height']}）"
                + ("（首张加载模型较慢，之后提速）" if completed == 0 else "")
            )
        else:
            hint = "等待中..."

        return {
            "job_name": job_name,
            "total": total,
            "completed": completed,
            "succeeded": succeeded,
            "failed": failed,
            "queue_running": self._queue_running,
            "avg_seconds": avg_seconds,
            "eta_seconds": eta_seconds,
            "current_hint": hint,
            "items": items,
            "log_tail": self._read_log_tail(records),
            "server_time": time.strftime("%H:%M:%S"),
        }


def make_handler(state: BatchDashboardState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            path = unquote(self.path.split("?", 1)[0])
            if path in ("/", "/index.html"):
                data = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if path == "/api/progress":
                payload = json.dumps(state.snapshot(), ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if path.startswith("/images/"):
                fname = Path(path).name
                fpath = (state.images_dir / fname).resolve()
                if str(fpath).startswith(str(state.images_dir.resolve())) and fpath.is_file():
                    data = fpath.read_bytes()
                    ctype = mimetypes.guess_type(str(fpath))[0] or "image/png"
                    self.send_response(200)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

            self.send_error(404)

    return Handler


def start_background_dashboard(
    manifest_path: Path,
    out_dir: Path,
    *,
    server_url: str = "",
    port: int = 8765,
    log_path: Path | None = None,
) -> tuple[ThreadingHTTPServer, BatchDashboardState, str]:
    state = BatchDashboardState(manifest_path, out_dir, server_url=server_url, log_path=log_path)
    state.start_queue_poller()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(state))
    actual_port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, state, f"http://127.0.0.1:{actual_port}"


def open_dashboard_url(url: str, app_name: str | None = None) -> None:
    if sys.platform == "darwin" and shutil.which("open"):
        cmd = ["open", "-a", app_name, url] if app_name else ["open", url]
        subprocess.run(cmd, capture_output=True, check=False)
        return
    import webbrowser

    webbrowser.open(url)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live two-column progress dashboard for comfyui-batch-gen.")
    parser.add_argument("--manifest", required=True, help="Path to prompts.json")
    parser.add_argument("--out", required=True, help="Batch output directory containing images/ and results.jsonl")
    parser.add_argument("--server", default="", help="Optional ComfyUI server URL for live queue polling")
    parser.add_argument("--log", default=None, help="Optional run log file path (default: <out>/run.log)")
    parser.add_argument("--port", type=int, default=8765, help="Local listen port (default: 8765)")
    parser.add_argument("--open", action="store_true", help="Open dashboard URL in browser on startup")
    parser.add_argument("--open-app", default=None, help="Optional macOS browser app name (e.g. 'Microsoft Edge')")
    args = parser.parse_args(argv)

    state = BatchDashboardState(
        Path(args.manifest),
        Path(args.out),
        server_url=args.server,
        log_path=Path(args.log) if args.log else None,
    )
    state.start_queue_poller()
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    print(f"📊 Batch live dashboard listening on {url}", flush=True)
    if args.open or args.open_app:
        open_dashboard_url(url, app_name=args.open_app)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        state.stop()
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

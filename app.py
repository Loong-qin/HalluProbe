#!/usr/bin/env python3
"""One-command zero-dependency Web Demo server for HalluProbe (LLaVA-NeXT-8B).

Usage:
  python app.py
  python app.py --host 0.0.0.0 --port 8765 --no-browser
"""
from __future__ import annotations

import argparse
import csv
import io
import ipaddress
import json
import mimetypes
import os
import queue
import socket
import subprocess
import threading
import time
import urllib.parse
import uuid
import webbrowser
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

from halluprobe import (
    DEFAULT_PARAMS,
    DEFAULT_THRESHOLD,
    SCORE_SPEC,
    HalluProbeDetector,
    classify,
    summarize_batch,
)
from workspace import (
    IMAGE_EXTS,
    default_dirs,
    list_dirs,
    resolve_path,
    runtime_capabilities,
    scan_base_model_dir,
    scan_images_dir,
    scan_lora_dir,
)

DEMO_ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Async Job Manager with Thread-Safe SSE Streaming
# ---------------------------------------------------------------------------

@dataclass
class DetectionJob:
    job_id: str
    base_model_dir: str
    lora_dir: str
    images_dir: str
    models: List[Dict[str, Any]]
    images: List[Dict[str, Any]]
    params: Dict[str, Any]
    status: str = "queued"
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    error: Optional[str] = None
    progress: Dict[str, Any] = field(default_factory=dict)
    raw_results: List[Dict[str, Any]] = field(default_factory=list)
    results: List[Dict[str, Any]] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    subscribers: List["queue.Queue[Dict[str, Any]]"] = field(default_factory=list)

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "job_id": self.job_id,
                "status": self.status,
                "base_model_dir": self.base_model_dir,
                "lora_dir": self.lora_dir,
                "images_dir": self.images_dir,
                "total_models": len(self.models),
                "total_images": len(self.images),
                "params": dict(self.params),
                "created_at": self.created_at,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "error": self.error,
                "progress": dict(self.progress),
                "results": list(self.results),
                "summary": dict(self.summary),
            }

    def publish(self, event_type: str, payload: Dict[str, Any]) -> None:
        msg = {"event": event_type, "data": payload}
        with self.lock:
            dead: List[queue.Queue] = []
            for q in self.subscribers:
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                if q in self.subscribers:
                    self.subscribers.remove(q)


class JobManager:
    def __init__(self, demo_root: Path) -> None:
        self.demo_root = demo_root.resolve()
        self._jobs: Dict[str, DetectionJob] = {}
        self._latest_job_id: Optional[str] = None
        self._lock = threading.Lock()
        self._gpu_lock = threading.Lock()

    @property
    def latest_job_id(self) -> Optional[str]:
        with self._lock:
            return self._latest_job_id

    def get_job(self, job_id: str) -> Optional[DetectionJob]:
        with self._lock:
            return self._jobs.get(job_id)

    def start_job(self, body: Dict[str, Any]) -> DetectionJob:
        if not runtime_capabilities()["live_inference_ready"]:
            raise RuntimeError("当前 Python 环境未安装 torch/transformers，请先执行 pip install -r requirements.txt。")

        base_in = str(body.get("base_model_dir", "")).strip()
        lora_in = str(body.get("lora_dir", "")).strip()
        images_in = str(body.get("images_dir", "")).strip()

        discovered: List[Dict[str, Any]] = []
        base_rel, lora_rel, base_for_lora = "", "", ""
        if base_in:
            b_scan = scan_base_model_dir(base_in, self.demo_root)
            base_rel = b_scan["path"]
            discovered.extend(b_scan["models"])
            if b_scan["models"]:
                base_for_lora = b_scan["models"][0]["resolved_path"]
        if lora_in:
            l_scan = scan_lora_dir(lora_in, self.demo_root)
            lora_rel = l_scan["path"]
            discovered.extend(l_scan["models"])

        i_scan = scan_images_dir(images_in, self.demo_root, preview_limit=0, include_all=True)
        if not discovered:
            raise ValueError("未在原始模型目录或 LoRA 目录中识别到有效的 LLaVA-NeXT-8B 模型")
        if i_scan["count"] == 0:
            raise ValueError("所选测试图像目录中未识别到有效图像（支持 jpg / png / webp / bmp）")

        selected = body.get("selected_model_ids")
        models = [m for m in discovered if m["id"] in set(selected)] if selected else list(discovered)
        if not models:
            raise ValueError("请至少勾选 1 个待检测模型")
        if any(m["mode"] == "lora" for m in models) and not base_for_lora:
            raise ValueError("检测 LoRA 模型时请同时填写有效的原始模型目录（如 models/base）")

        raw_p = body.get("params") or {}
        images = list(i_scan["images"])
        max_images = raw_p.get("max_images")
        if max_images is not None and int(max_images) > 0:
            images = images[: int(max_images)]

        threshold = float(raw_p.get("threshold", DEFAULT_THRESHOLD))
        params = {
            "top_n": max(1, min(50, int(raw_p.get("top_n", 10)))),
            "use_apc_pool_cutoff": bool(raw_p.get("use_apc_pool_cutoff", True)),
            "lambda_contrast": max(0.0, min(3.0, float(raw_p.get("lambda_contrast", 1.0)))),
            "noise_step": max(0, min(999, int(raw_p.get("noise_step", 500)))),
            "apc_beta": max(0.005, min(0.8, float(raw_p.get("apc_beta", 0.1)))),
            "max_new_tokens": max(4, min(256, int(raw_p.get("max_new_tokens", 24)))),
            "prompt": str(raw_p.get("prompt", "Describe this image.")).strip() or "Describe this image.",
            "resize_512": bool(raw_p.get("resize_512", True)),
            "seed": int(raw_p.get("seed", 2026)),
            "threshold": threshold,
            "base_model_path": base_for_lora,
            "max_images": len(images),
        }

        job = DetectionJob(
            job_id=uuid.uuid4().hex[:10],
            base_model_dir=base_rel,
            lora_dir=lora_rel,
            images_dir=i_scan["path"],
            models=models,
            images=images,
            params=params,
            progress={
                "overall_pct": 0.0,
                "completed_models": 0,
                "total_models": len(models),
                "current_model_index": 0,
                "current_model_name": "",
                "current_image_index": 0,
                "total_images": len(images),
                "stage": "queued",
                "elapsed_sec": 0.0,
                "eta_sec": None,
            },
            summary=summarize_batch([], threshold=threshold),
        )
        with self._lock:
            self._jobs[job.job_id] = job
            self._latest_job_id = job.job_id

        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job

    def subscribe(self, job_id: str) -> Optional["queue.Queue[Dict[str, Any]]"]:
        job = self.get_job(job_id)
        if not job:
            return None
        q: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=256)
        with job.lock:
            job.subscribers.append(q)
        return q

    def unsubscribe(self, job_id: str, q: "queue.Queue[Dict[str, Any]]") -> None:
        job = self.get_job(job_id)
        if job:
            with job.lock:
                if q in job.subscribers:
                    job.subscribers.remove(q)

    def cancel_job(self, job_id: str) -> bool:
        job = self.get_job(job_id)
        if not job:
            return False
        job.cancel_event.set()
        return True

    def rescore_job(self, job_id: str, threshold: float) -> Dict[str, Any]:
        job = self.get_job(job_id)
        if not job:
            raise KeyError("任务不存在")
        tau = float(threshold)
        with job.lock:
            job.params["threshold"] = tau
            job.results = [classify(r, threshold=tau) for r in job.raw_results]
            job.summary = summarize_batch(job.raw_results, threshold=tau)
            snap = {"threshold": tau, "results": list(job.results), "summary": dict(job.summary)}
        job.publish("rescored", snap)
        return snap

    def export_job(self, job_id: str, fmt: str = "json") -> tuple[bytes, str, str]:
        job = self.get_job(job_id)
        if not job:
            raise KeyError("任务不存在")
        snap = job.snapshot()
        if fmt == "csv":
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow([
                "model_id", "model_name", "arch_label", "images_processed",
                "verdict", "score_p1_minus_p2", "threshold", "margin",
                "top1_word", "top1_diff", "top1_prob",
                "top2_word", "top2_diff", "top2_prob",
                "pool_vocab_size", "total_diff", "elapsed_sec",
            ])
            for r in snap["results"]:
                w.writerow([
                    r.get("model_id"), r.get("model_name"), r.get("arch_label"), r.get("images_processed"),
                    r.get("verdict"), r.get("score"), r.get("threshold"), r.get("margin"),
                    r.get("top1_word"), r.get("top1_diff"), r.get("top1_prob"),
                    r.get("top2_word"), r.get("top2_diff"), r.get("top2_prob"),
                    r.get("pool_vocab_size"), r.get("total_diff"), r.get("elapsed_sec"),
                ])
            return buf.getvalue().encode("utf-8-sig"), "text/csv; charset=utf-8", f"halluprobe_{job_id}.csv"
        raw = json.dumps(snap, indent=2, ensure_ascii=False).encode("utf-8")
        return raw, "application/json; charset=utf-8", f"halluprobe_{job_id}.json"

    def _run(self, job: DetectionJob) -> None:
        job.started_at = time.time()
        job.status = "running"
        total_m, total_i = len(job.models), len(job.images)
        total_steps = max(1, total_m * total_i)
        detector = HalluProbeDetector(demo_root=self.demo_root)
        try:
            with self._gpu_lock:
                for m_idx, entry in enumerate(job.models):
                    if job.cancel_event.is_set():
                        raise InterruptedError("用户中止了检测任务")

                    with job.lock:
                        job.progress.update({
                            "current_model_index": m_idx + 1,
                            "current_model_name": entry["name"],
                            "current_image_index": 0,
                            "stage": "loading_model",
                            "elapsed_sec": round(time.time() - job.started_at, 2),
                        })
                        p_copy = dict(job.progress)
                    job.publish("progress", p_copy)

                    def on_prog(info: Dict[str, Any], _mi: int = m_idx, _name: str = entry["name"]) -> None:
                        img_i = int(info.get("image_index", 0))
                        done = _mi * total_i + img_i
                        elapsed = time.time() - (job.started_at or time.time())
                        eta = round((elapsed / done) * (total_steps - done), 1) if done > 0 else None
                        with job.lock:
                            job.progress.update({
                                "overall_pct": round(min(99.9, (done / total_steps) * 100.0), 1),
                                "completed_models": _mi,
                                "current_model_index": _mi + 1,
                                "current_model_name": _name,
                                "current_image_index": img_i,
                                "total_images": total_i,
                                "stage": info.get("stage", "decoding"),
                                "elapsed_sec": round(elapsed, 2),
                                "eta_sec": eta,
                            })
                            snap_p = dict(job.progress)
                        job.publish("progress", snap_p)

                    raw = detector.scan_model(entry, job.images, job.params, on_prog, job.cancel_event.is_set)
                    done_u = (m_idx + 1) * total_i
                    elapsed = time.time() - job.started_at
                    eta = round((elapsed / done_u) * (total_steps - done_u), 1) if done_u < total_steps else 0.0

                    with job.lock:
                        tau = job.params["threshold"]
                        job.raw_results.append(raw)
                        scored = classify(raw, threshold=tau)
                        job.results.append(scored)
                        job.summary = summarize_batch(job.raw_results, threshold=tau)
                        job.progress.update({
                            "overall_pct": round((done_u / total_steps) * 100.0, 1),
                            "completed_models": m_idx + 1,
                            "stage": "model_scored",
                            "elapsed_sec": round(elapsed, 2),
                            "eta_sec": eta,
                        })
                        s_copy, p_copy = dict(job.summary), dict(job.progress)
                    job.publish("model_done", {"result": scored, "summary": s_copy, "progress": p_copy})

            job.status = "completed"
            job.finished_at = time.time()
            with job.lock:
                job.progress.update({
                    "overall_pct": 100.0,
                    "completed_models": total_m,
                    "stage": "completed",
                    "elapsed_sec": round(job.finished_at - job.started_at, 2),
                    "eta_sec": 0.0,
                })
            job.publish("completed", job.snapshot())
        except InterruptedError:
            job.status = "cancelled"
            job.finished_at = time.time()
            with job.lock:
                job.progress.update({"stage": "cancelled", "elapsed_sec": round(job.finished_at - job.started_at, 2)})
            job.publish("cancelled", job.snapshot())
        except Exception as exc:
            job.status = "error"
            job.error = str(exc)
            job.finished_at = time.time()
            with job.lock:
                job.progress["stage"] = "error"
            job.publish("error", {"error": str(exc), "snapshot": job.snapshot()})
        finally:
            detector.release()


# ---------------------------------------------------------------------------
# Zero-Dependency HTTP + SSE Server
# ---------------------------------------------------------------------------

class DemoServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address, handler_cls, demo_root: Path):
        self.demo_root = demo_root.resolve()
        self.web_dir = self.demo_root / "web"
        self.job_manager = JobManager(demo_root=self.demo_root)
        super().__init__(server_address, handler_cls)


class DemoHandler(BaseHTTPRequestHandler):
    server: DemoServer  # type: ignore[assignment]

    def log_message(self, fmt: str, *args: Any) -> None:
        if args and len(args) >= 2 and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)

    def _send_json(self, data: Any, status: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(self, raw: bytes, ctype: str, status: int = 200, extra: Optional[Dict[str, str]] = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-cache")
        if extra:
            for k, v in extra.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def _serve_file(self, fp: Path) -> None:
        if not fp.is_file():
            self._send_json({"error": "Not found"}, status=404)
            return
        overrides = {
            ".js": "application/javascript; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".html": "text/html; charset=utf-8",
            ".svg": "image/svg+xml",
        }
        mime, _ = mimetypes.guess_type(str(fp))
        self._send_bytes(fp.read_bytes(), overrides.get(fp.suffix, mime or "application/octet-stream"))

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path, qs = parsed.path, urllib.parse.parse_qs(parsed.query)

        if path == "/api/bootstrap":
            self._send_json({
                "capabilities": runtime_capabilities(),
                "score_spec": SCORE_SPEC,
                "defaults": {**default_dirs(self.server.demo_root), **DEFAULT_PARAMS},
                "latest_job_id": self.server.job_manager.latest_job_id,
            })
            return

        if path == "/api/fs/list":
            self._send_json(list_dirs(qs.get("path", [""])[0], self.server.demo_root))
            return

        if path == "/api/image":
            img_str = qs.get("path", [""])[0]
            try:
                img_path = resolve_path(img_str, self.server.demo_root)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
                return
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                self._send_json({"error": "Invalid image file"}, status=404)
                return
            mime, _ = mimetypes.guess_type(str(img_path))
            self._send_bytes(img_path.read_bytes(), mime or "image/jpeg")
            return

        if path.startswith("/api/jobs/"):
            parts = path.strip("/").split("/")
            if len(parts) == 3:
                job = self.server.job_manager.get_job(parts[2])
                self._send_json(job.snapshot(), 200) if job else self._send_json({"error": "Job not found"}, 404)
                return
            if len(parts) == 4 and parts[3] == "events":
                self._handle_sse(parts[2])
                return
            if len(parts) == 4 and parts[3] == "export":
                fmt = qs.get("format", ["json"])[0]
                try:
                    raw, ctype, fname = self.server.job_manager.export_job(parts[2], fmt=fmt)
                    self._send_bytes(raw, ctype, extra={"Content-Disposition": f'attachment; filename="{fname}"'})
                except KeyError:
                    self._send_json({"error": "Job not found"}, 404)
                return

        if path in ("/", "/studio", "/studio/"):
            self._serve_file(self.server.web_dir / "index.html")
            return

        candidate = (self.server.web_dir / path.lstrip("/")).resolve()
        if str(candidate).startswith(str(self.server.web_dir.resolve())) and candidate.is_file():
            self._serve_file(candidate)
            return

        self._send_json({"error": f"Route not found: {path}"}, status=404)

    def do_POST(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
        except Exception as exc:
            self._send_json({"error": f"无效的 JSON 请求体: {exc}"}, status=400)
            return

        try:
            if path == "/api/scan/base-model":
                self._send_json(scan_base_model_dir(str(body.get("path", "")), self.server.demo_root))
                return
            if path == "/api/scan/lora-models":
                self._send_json(scan_lora_dir(str(body.get("path", "")), self.server.demo_root))
                return
            if path == "/api/scan/images":
                self._send_json(scan_images_dir(str(body.get("path", "")), self.server.demo_root))
                return
            if path == "/api/jobs":
                job = self.server.job_manager.start_job(body)
                self._send_json({"job_id": job.job_id, "snapshot": job.snapshot()}, status=201)
                return
            if path.startswith("/api/jobs/"):
                parts = path.strip("/").split("/")
                if len(parts) == 4 and parts[3] == "cancel":
                    ok = self.server.job_manager.cancel_job(parts[2])
                    self._send_json({"cancelled": ok}, status=200 if ok else 404)
                    return
                if len(parts) == 4 and parts[3] == "rescore":
                    tau = float(body.get("threshold", DEFAULT_THRESHOLD))
                    self._send_json(self.server.job_manager.rescore_job(parts[2], threshold=tau))
                    return
            self._send_json({"error": f"Unknown endpoint: {path}"}, status=404)
        except (FileNotFoundError, KeyError) as exc:
            self._send_json({"error": str(exc)}, status=404)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=400)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    def _handle_sse(self, job_id: str) -> None:
        job = self.server.job_manager.get_job(job_id)
        q = self.server.job_manager.subscribe(job_id) if job else None
        if not job or q is None:
            self._send_json({"error": "Job not found"}, status=404)
            return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def emit(name: str, obj: Any) -> bool:
            try:
                self.wfile.write(f"event: {name}\ndata: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()
                return True
            except OSError:
                return False

        try:
            if not emit("snapshot", job.snapshot()):
                return
            while True:
                try:
                    msg = q.get(timeout=12.0)
                except queue.Empty:
                    if not emit("ping", {"ts": 1}):
                        break
                    continue
                if not emit(msg["event"], msg["data"]):
                    break
        finally:
            self.server.job_manager.unsubscribe(job_id, q)


def _detect_lan_ip() -> str:
    cands: List[str] = []
    if os.name != "nt":
        try:
            cands.extend(subprocess.check_output(["hostname", "-I"], text=True, timeout=2).split())
        except Exception:
            pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        cands.append(s.getsockname()[0])
        s.close()
    except Exception:
        pass
    for ip in cands:
        try:
            addr = ipaddress.IPv4Address(ip)
            if not (addr.is_loopback or addr.is_link_local or addr.is_multicast or addr in ipaddress.IPv4Network("198.18.0.0/15")):
                return ip
        except ValueError:
            continue
    return "127.0.0.1"


def main() -> None:
    ap = argparse.ArgumentParser(description="HalluProbe LLaVA-NeXT-8B Web Demo")
    ap.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    ap.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = ap.parse_args()

    httpd = DemoServer((args.host, args.port), DemoHandler, demo_root=DEMO_ROOT)
    caps = runtime_capabilities()
    lan_ip = _detect_lan_ip() if args.host in ("0.0.0.0", "") else args.host
    local_url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '') else args.host}:{args.port}/"

    print("=" * 60)
    print("  HalluProbe Demo · LLaVA-NeXT-8B")
    print("=" * 60)
    print(f"  本机访问   : {local_url}")
    if lan_ip != "127.0.0.1":
        print(f"  局域网访问 : http://{lan_ip}:{args.port}/")
    if caps["live_inference_ready"] and caps["cuda_available"]:
        print(f"  运行环境   : GPU 就绪 ({caps['gpu_name']}, {caps['gpu_vram_gb']} GB)")
    elif caps["live_inference_ready"]:
        print("  运行环境   : CPU 可用（建议在 GPU 环境中运行）")
    else:
        print("  运行环境   : 仅 UI 就绪（运行检测请先 pip install -r requirements.txt）")
    print("  按 Ctrl+C 停止服务。")
    print("=" * 60, flush=True)

    if not args.no_browser:
        threading.Thread(target=lambda: (time.sleep(0.5), webbrowser.open(local_url)), daemon=True).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止。")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()

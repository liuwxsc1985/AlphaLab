"""Zero-dependency HTTP + SSE server for the AlphaLab local web management console."""

from __future__ import annotations

import json
import mimetypes
import os
import queue
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from alphalab.web.service import AlphaLabWebService

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")


def create_handler(service: AlphaLabWebService, token: str | None = None) -> type[BaseHTTPRequestHandler]:
    class AlphaLabHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Keep console output concise
            pass

        def _check_auth(self, query: dict[str, list[str]]) -> bool:
            if not token:
                return True
            auth_hdr = self.headers.get("Authorization", "")
            if auth_hdr == f"Bearer {token}":
                return True
            if query.get("token", [""])[0] == token:
                return True
            self._send_json({"error": "Unauthorized: missing or invalid ALPHALAB_WEB_TOKEN"}, HTTPStatus.UNAUTHORIZED)
            return False

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            data = _json_bytes(payload)
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _send_bytes(self, data: bytes, content_type: str, filename: str | None = None) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8")) if raw else {}

        def _serve_static(self, rel_path: str) -> None:
            clean = rel_path.lstrip("/") or "index.html"
            target = (STATIC_DIR / clean).resolve()
            if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
                target = STATIC_DIR / "index.html"
            ctype, _ = mimetypes.guess_type(str(target))
            if target.suffix == ".js":
                ctype = "application/javascript; charset=utf-8"
            elif target.suffix == ".css":
                ctype = "text/css; charset=utf-8"
            elif target.suffix == ".html":
                ctype = "text/html; charset=utf-8"
            self._send_bytes(target.read_bytes(), ctype or "application/octet-stream")

        def _stream_job_sse(self, job_id: str) -> None:
            job = service.jobs.get_job(job_id)
            if not job:
                self._send_json({"error": f"任务不存在: {job_id}"}, HTTPStatus.NOT_FOUND)
                return

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()

            # Send existing log snapshot first
            existing = service.jobs.read_logs(job_id, tail=400)
            if existing:
                for line in existing.splitlines():
                    chunk = f"data: {json.dumps({'line': line}, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(chunk)
                self.wfile.flush()

            if job["status"] != "running":
                done_msg = f"event: done\ndata: {json.dumps({'status': job['status']}, ensure_ascii=False)}\n\n"
                self.wfile.write(done_msg.encode("utf-8"))
                self.wfile.flush()
                return

            q = service.jobs.subscribe(job_id)
            try:
                while True:
                    try:
                        item = q.get(timeout=15.0)
                    except queue.Empty:
                        self.wfile.write(b": heartbeat\n\n")
                        self.wfile.flush()
                        cur = service.jobs.get_job(job_id)
                        if cur and cur["status"] != "running":
                            done_msg = f"event: done\ndata: {json.dumps({'status': cur['status']}, ensure_ascii=False)}\n\n"
                            self.wfile.write(done_msg.encode("utf-8"))
                            self.wfile.flush()
                            break
                        continue

                    if item is None:
                        cur = service.jobs.get_job(job_id)
                        st = cur["status"] if cur else "finished"
                        done_msg = f"event: done\ndata: {json.dumps({'status': st}, ensure_ascii=False)}\n\n"
                        self.wfile.write(done_msg.encode("utf-8"))
                        self.wfile.flush()
                        break

                    chunk = f"data: {json.dumps({'line': item}, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                service.jobs.unsubscribe(job_id, q)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)

            if not path.startswith("/api/"):
                self._serve_static(path)
                return

            if not self._check_auth(query):
                return

            try:
                if path == "/api/overview":
                    self._send_json(service.get_overview())
                elif path == "/api/health":
                    self._send_json(service.get_system_health())
                elif path == "/api/paper":
                    subdir = query.get("subdir", ["plan1b_paper"])[0]
                    self._send_json(service.get_paper_data(subdir))
                elif path == "/api/paper/export":
                    subdir = query.get("subdir", ["plan1b_paper"])[0]
                    p = service.get_paper_csv_path(subdir)
                    if not p:
                        self._send_json({"error": "未找到目标持仓 CSV"}, HTTPStatus.NOT_FOUND)
                    else:
                        self._send_bytes(p.read_bytes(), "text/csv; charset=utf-8", filename=f"{subdir}_target_weights.csv")
                elif path == "/api/strategies":
                    self._send_json({"strategies": service.list_strategies()})
                elif path.startswith("/api/strategies/"):
                    name = urllib.parse.unquote(path[len("/api/strategies/") :])
                    self._send_json(service.get_strategy(name))
                elif path == "/api/factors":
                    reg = query.get("registry", ["mined"])[0]
                    st = query.get("status", ["all"])[0]
                    q_str = query.get("q", [""])[0]
                    self._send_json(service.list_factors(reg, st, q_str))
                elif path == "/api/mining":
                    self._send_json(service.get_mining_summary())
                elif path == "/api/reports":
                    self._send_json({"reports": service.list_reports()})
                elif path.startswith("/api/reports/"):
                    name = urllib.parse.unquote(path[len("/api/reports/") :])
                    self._send_json(service.get_report(name))
                elif path == "/api/jobs":
                    limit = int(query.get("limit", ["30"])[0])
                    self._send_json(
                        {
                            "active_heavy_job": service.jobs.get_active_heavy_job(),
                            "jobs": service.jobs.list_jobs(limit=limit),
                        }
                    )
                elif path.startswith("/api/jobs/") and path.endswith("/logs"):
                    jid = urllib.parse.unquote(path[len("/api/jobs/") : -len("/logs")])
                    self._send_json({"job_id": jid, "logs": service.jobs.read_logs(jid, tail=400)})
                elif path.startswith("/api/jobs/") and path.endswith("/stream"):
                    jid = urllib.parse.unquote(path[len("/api/jobs/") : -len("/stream")])
                    self._stream_job_sse(jid)
                elif path.startswith("/api/jobs/"):
                    jid = urllib.parse.unquote(path[len("/api/jobs/") :])
                    job = service.jobs.get_job(jid)
                    if not job:
                        self._send_json({"error": "任务不存在"}, HTTPStatus.NOT_FOUND)
                    else:
                        self._send_json(job)
                else:
                    self._send_json({"error": f"未知接口: {path}"}, HTTPStatus.NOT_FOUND)
            except FileNotFoundError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)
            if not self._check_auth(query):
                return

            try:
                body = self._read_json_body()

                if path.startswith("/api/strategies/"):
                    name = urllib.parse.unquote(path[len("/api/strategies/") :])
                    content = str(body.get("content", ""))
                    res = service.save_strategy(name, content)
                    self._send_json(res)
                elif path.startswith("/api/factors/") and path.endswith("/note"):
                    fid = urllib.parse.unquote(path[len("/api/factors/") : -len("/note")])
                    zh_desc = str(body.get("zh_desc", ""))
                    res = service.jobs.save_factor_note(fid, zh_desc)
                    self._send_json(res)
                elif path == "/api/jobs/run":
                    job = _dispatch_job(service, body)
                    self._send_json(job, HTTPStatus.ACCEPTED)
                elif path.startswith("/api/jobs/") and path.endswith("/cancel"):
                    jid = urllib.parse.unquote(path[len("/api/jobs/") : -len("/cancel")])
                    res = service.jobs.cancel_job(jid)
                    self._send_json(res)
                else:
                    self._send_json({"error": f"未知接口: {path}"}, HTTPStatus.NOT_FOUND)
            except RuntimeError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.CONFLICT)
            except (ValueError, KeyError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return AlphaLabHandler


def _dispatch_job(service: AlphaLabWebService, body: dict[str, Any]) -> dict[str, Any]:
    kind = str(body.get("kind", "")).strip()
    if kind == "paper":
        spec = str(body.get("spec", "configs/strategies/plan1b.toml")).strip()
        args = ["paper", spec]
        if body.get("start"):
            args.extend(["--start", str(body["start"])])
        if body.get("cash"):
            args.extend(["--cash", str(body["cash"])])
        return service.jobs.start_cli_job("paper", f"模拟盘更新 ({Path(spec).name})", args, body)

    if kind == "run":
        spec = str(body.get("spec", "configs/strategies/plan1b.toml")).strip()
        return service.jobs.start_cli_job("run", f"策略回测 ({Path(spec).name})", ["run", spec], body)

    if kind == "pit-build":
        start_y = int(body.get("start_year", 2009))
        end_y = int(body.get("end_year", 2026))
        mem_lim = str(body.get("memory_limit", "2GB"))
        args = ["pit-build", "--start-year", str(start_y), "--end-year", str(end_y), "--memory-limit", mem_lim]
        return service.jobs.start_cli_job("pit-build", f"PIT 预物化 ({start_y}–{end_y})", args, body)

    if kind == "mine":
        backend = str(body.get("backend", "opencode"))
        model = str(body.get("model", "opencode-go/ds41f-1214"))
        rounds = int(body.get("rounds", 3))
        batch = int(body.get("batch", 6))
        horizon = int(body.get("horizon", 5))
        workers = int(body.get("workers", 4))
        args = [
            "mine",
            "--backend",
            backend,
            "--model",
            model,
            "--rounds",
            str(rounds),
            "--batch",
            str(batch),
            "--horizon",
            str(horizon),
            "--workers",
            str(workers),
        ]
        if body.get("v2"):
            args.append("--v2")
        if body.get("focus"):
            args.extend(["--focus", str(body["focus"])])
        return service.jobs.start_cli_job("mine", f"自动因子挖掘 ({model}, {rounds}轮×{batch})", args, body)

    if kind == "disk":
        return service.jobs.start_cli_job("disk", "磁盘空间守卫检查", ["disk"], body)

    raise ValueError(f"不支持的任务类型: {kind}")


def create_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    service: AlphaLabWebService | None = None,
) -> ThreadingHTTPServer:
    svc = service or AlphaLabWebService()
    token = os.environ.get("ALPHALAB_WEB_TOKEN") or None
    handler_cls = create_handler(svc, token=token)
    return ThreadingHTTPServer((host, port), handler_cls)


def serve(host: str = "127.0.0.1", port: int = 8080, open_browser: bool = False) -> None:
    httpd = create_server(host=host, port=port)
    url = f"http://{host}:{port}"
    print(f"AlphaLab Web 管理端已启动 -> {url}  (Ctrl+C 退出)")
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nAlphaLab Web 管理端已停止。")
    finally:
        httpd.server_close()

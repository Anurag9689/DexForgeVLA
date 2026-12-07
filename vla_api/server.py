"""
Zero-dependency HTTP/JSON server hosting any `BaseVLAPolicy` over the network.

Run your VLA model inside its own Python/CUDA/JAX environment (OpenVLA, Octo, Pi0,
SmolVLA, TinyTactVLA, etc.) and let DexGraspVLA Studio connect over localhost or LAN:

    python -m vla_api.server --policy my_vla_module:MyVLA --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional

from vla_api.policy import BaseVLAPolicy, load_vla_policy
from vla_api.schema import API_SCHEMA_VERSION, ObservationPacket


class VLAPolicyServer:
    """Thread-safe HTTP server exposing `GET /health`, `POST /reset`, and `POST /predict`."""

    def __init__(self, policy: BaseVLAPolicy, host: str = "127.0.0.1", port: int = 8000) -> None:
        self.policy = policy
        self.host = str(host)
        self.port = int(port)
        self._policy_lock = threading.Lock()
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

        outer = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass  # Keep stdout clean during high-frequency control loops

            def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> Dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                return json.loads(raw.decode("utf-8"))

            def do_GET(self) -> None:  # noqa: N802
                if self.path.rstrip("/") == "/health":
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "schema_version": API_SCHEMA_VERSION,
                            "policy": outer.policy.info(),
                        },
                    )
                    return
                self._send_json(404, {"error": f"Unknown route: {self.path}"})

            def do_POST(self) -> None:  # noqa: N802
                route = self.path.rstrip("/")
                try:
                    payload = self._read_json()
                    if route == "/reset":
                        with outer._policy_lock:
                            outer.policy.reset(
                                instruction=str(payload.get("instruction", "")),
                                metadata=payload.get("metadata"),
                            )
                        self._send_json(200, {"status": "ok"})
                        return

                    if route == "/predict":
                        t0 = time.perf_counter()
                        obs = ObservationPacket.from_json_dict(payload)
                        with outer._policy_lock:
                            chunk = outer.policy.predict(obs)
                        latency_ms = (time.perf_counter() - t0) * 1000.0
                        resp = chunk.to_json_dict()
                        resp.setdefault("info", {})
                        resp["info"]["server_latency_ms"] = round(latency_ms, 3)
                        self._send_json(200, resp)
                        return

                    self._send_json(404, {"error": f"Unknown route: {self.path}"})
                except Exception as exc:
                    self._send_json(
                        500,
                        {
                            "error": str(exc),
                            "traceback": traceback.format_exc(limit=8),
                        },
                    )

        self._handler_cls = _Handler

    @property
    def url(self) -> str:
        port = self._httpd.server_address[1] if self._httpd is not None else self.port
        return f"http://{self.host}:{port}"

    def start(self, background: bool = False) -> "VLAPolicyServer":
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._handler_cls)
        self.port = int(self._httpd.server_address[1])
        if background:
            self._thread = threading.Thread(
                target=self._httpd.serve_forever,
                name="VLAPolicyServer",
                daemon=True,
            )
            self._thread.start()
        else:
            print(f"[VLAPolicyServer] Serving {self.policy.info()} on {self.url}")
            try:
                self._httpd.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                self.stop()
        return self

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
            self._thread = None


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve a DexGraspVLA-compatible VLA policy over HTTP/JSON")
    parser.add_argument(
        "--policy",
        type=str,
        default="hold",
        help="Registered policy name ('hold', 'tinytact') or 'module.path:ClassName'",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint path forwarded to policy")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind address (use 0.0.0.0 for LAN)")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port")
    args = parser.parse_args()

    kwargs: Dict[str, Any] = {}
    if args.checkpoint:
        kwargs["checkpoint"] = args.checkpoint
    policy = load_vla_policy(args.policy, **kwargs)
    try:
        VLAPolicyServer(policy, host=args.host, port=args.port).start(background=False)
    finally:
        policy.close()


if __name__ == "__main__":
    main()

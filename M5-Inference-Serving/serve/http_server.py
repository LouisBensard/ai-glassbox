"""minigpt/serve/http_server.py — a minimal streaming HTTP front end (M5 build Stage 4; chapter steps 1, 15).

Python's standard library only: one thread runs the Engine's loop (a pass whenever
there is work); each HTTP request is a handler thread that hands its Request to
the engine and then relays the text the engine produces for it.  With
"stream": true the response is server-sent events (step 15): the connection stays
open and each piece of text goes out as a line `data: {...}` followed by a blank
line, ending with `data: [DONE]`.  Without it, one JSON body at the end, with the
request's clocks.

  POST /v1/completions   {"prompt": "...", "max_tokens": 64, "temperature": 0.8, "top_p": 0.9,
                          "stop": ["###"], "stream": true, "template": "instruct" | "raw"}

Usage (Stage 4):
  python serve/http_server.py --ckpt posttrain/ckpt_grpo.pt --tokeniser data_fw/tokeniser.json --port 8000
  curl -N localhost:8000/v1/completions -d '{"prompt": "Name a color.", "max_tokens": 16, "stream": true}'
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import queue
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from serve.engine import Request  # noqa: E402


class EngineThread:
    """Infrastructure: owns the Engine.  add() and step() run under one lock; the
    loop sleeps on a condition variable when there is nothing to do."""

    def __init__(self, engine):
        self.engine, self.lock, self.cv = engine, threading.Lock(), threading.Condition()
        self.queues: dict = {}
        self.ids = itertools.count()
        engine.on_text = self._on_text
        self.alive = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _on_text(self, req_id, text, finished):
        self.queues[req_id].put((text, finished))

    def submit(self, req: Request) -> queue.Queue:
        q = queue.Queue()
        with self.lock:
            self.queues[req.id] = q
            self.engine.add(req)
        with self.cv:
            self.cv.notify()
        return q

    def _loop(self):
        while self.alive:
            with self.lock:
                worked = self.engine.scheduler.has_work() and self.engine.step() > 0
            if not worked:
                with self.cv:
                    self.cv.wait(timeout=0.01)

    def stop(self):
        self.alive = False


def make_handler(et: EngineThread):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            if self.path != "/v1/completions":
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            req = Request(id=f"req-{next(et.ids)}", prompt=body["prompt"], n_max=int(body.get("max_tokens", 64)),
                          temperature=float(body.get("temperature", 0.0)), top_p=float(body.get("top_p", 1.0)),
                          top_k=int(body.get("top_k", 0)), stop=list(body.get("stop", [])),
                          stream=bool(body.get("stream", False)), template=body.get("template", "instruct"))
            try:
                q = et.submit(req)
            except AssertionError as e:                    # the request cannot fit the model's context
                self._json(400, {"error": str(e)})
                return
            if req.stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                while True:
                    text, finished = q.get()
                    if text:
                        self.wfile.write(f"data: {json.dumps({'id': req.id, 'text': text})}\n\n".encode())
                        self.wfile.flush()
                    if finished:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        break
                self.close_connection = True
            else:
                parts = []
                while True:
                    text, finished = q.get()
                    parts.append(text)
                    if finished:
                        break
                _, seq, m, _ = et.engine.reqs[req.id]
                self._json(200, {"id": req.id, "text": "".join(parts),
                                 "usage": {"prompt_tokens": m.prompt_tokens, "completion_tokens": len(seq.generated)},
                                 "finish_reason": m.finish_reason,
                                 "metrics": {"ttft_ms": 1e3 * m.ttft, "tpot_ms": 1e3 * m.tpot, "e2e_ms": 1e3 * m.e2e}})

        def _json(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):                      # quiet
            pass

    return Handler


def serve(engine, host: str = "127.0.0.1", port: int = 8000) -> tuple[ThreadingHTTPServer, EngineThread]:
    """Start the engine thread and the HTTP server (not yet serving: call
    serve_forever, or run it in a thread as tests/test_http.py does)."""
    et = EngineThread(engine)
    return ThreadingHTTPServer((host, port), make_handler(et)), et


def main() -> None:
    from posttrain.common import load_checkpoint, pick_device
    from serve.engine import Engine
    from serve.paged_cache import PagedKVCache
    from serve.scheduler import Scheduler
    from tokeniser import Tokeniser
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokeniser", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--token-budget", type=int, default=256)
    ap.add_argument("--cache-blocks", type=int, default=2048)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    dev = pick_device(a.device)
    model, _ = load_checkpoint(a.ckpt, dev)
    cache = PagedKVCache(model.cfg, a.cache_blocks, 16, dev)
    engine = Engine(model, Tokeniser.load(a.tokeniser), cache, Scheduler(cache, a.max_batch, a.token_budget))
    httpd, _ = serve(engine, port=a.port)
    print(f"serving {a.ckpt} on http://127.0.0.1:{a.port}/v1/completions ({dev.type}); Ctrl-C stops")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

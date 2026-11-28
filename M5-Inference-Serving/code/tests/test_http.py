"""M5 Stage 4: the HTTP front end streams the same text the engine produces,
as server-sent events ending in [DONE], and the non-streaming form returns the
whole text with the request's clocks.
Run: python -m pytest tests/test_http.py -q"""
import json
import threading
import urllib.request

import torch

from bench.trace import PASSAGE, PREAMBLE_LINES
from model import Config, MiniGPT
from serve.engine import Engine
from serve.http_server import serve
from serve.paged_cache import PagedKVCache
from serve.scheduler import Scheduler
from tokeniser import Tokeniser


def _post(port, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=30).read().decode()


def test_stream_and_plain_agree():
    tok = Tokeniser.train(" ".join(PREAMBLE_LINES * 10 + PASSAGE * 10), 320)
    torch.manual_seed(0)
    model = MiniGPT(Config(vocab_size=320, d_model=32, n_layers=2, n_heads=2, n_kv_heads=2, d_ff=64, context=128)).eval()
    cache = PagedKVCache(model.cfg, 64)
    httpd, et = serve(Engine(model, tok, cache, Scheduler(cache, max_batch=8, token_budget=32)), port=0)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        body = {"prompt": "Name a color.", "max_tokens": 20, "temperature": 0.0}
        plain = json.loads(_post(port, body))
        events = [l[len("data: "):] for l in _post(port, dict(body, stream=True)).split("\n\n") if l.startswith("data: ")]
        assert events[-1] == "[DONE]" and len(events) >= 2
        streamed = "".join(json.loads(e)["text"] for e in events[:-1])
        assert streamed == plain["text"]
        assert plain["usage"]["completion_tokens"] >= 1 and plain["metrics"]["ttft_ms"] > 0
    finally:
        et.stop(); httpd.shutdown()

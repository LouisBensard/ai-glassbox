"""M7 Stage 5 (and the Stage 7 measurements): the judge, its client, and the calibration
measurements, checked against the chapter's worked numbers and against planted biases.
No test needs an API key or the network: the real client is exercised against a local server.
Run: python -m pytest tests/test_eval_judge.py -q"""
import json
import random
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from eval.calibrate import cohen_kappa, length_controlled, position_flip, self_preference, sigmoid
from eval.judge import (AnthropicClient, AnthropicJudge, JudgeError, StubJudge, get_judge, judge_both_orders,
                        load_api_key, parse_verdict)


def test_parse_verdict():
    assert [parse_verdict(t) for t in ["First", " second.", "Tie", "I think the second", "neither"]] == \
        ["first", "second", "tie", "second", "invalid"]


def test_key_from_env_then_dotenv_and_placeholder_is_none(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    env = tmp_path / ".env"
    assert load_api_key(str(env)) is None
    env.write_text("# comment\nANTHROPIC_API_KEY=sk-ant-REPLACE-ME\n")
    assert load_api_key(str(env)) is None
    env.write_text('ANTHROPIC_API_KEY="sk-test-123"\n')
    assert load_api_key(str(env)) == "sk-test-123"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-env-456")
    assert load_api_key(str(env)) == "sk-env-456"


def test_no_key_falls_back_to_stub_with_message(monkeypatch, capsys, tmp_path):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)                                       # no .env here
    j = get_judge()
    assert isinstance(j, StubJudge) and "SKIP real judge" in capsys.readouterr().out


# ------------------------------------------------------- the real client, against a local server
class _Fake(BaseHTTPRequestHandler):
    log = []
    fail_first = 0

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        _Fake.log.append(dict(headers={k.lower(): v for k, v in self.headers.items()}, body=body))
        if _Fake.fail_first > 0:
            _Fake.fail_first -= 1
            self.send_response(529); self.send_header("retry-after", "0"); self.end_headers()
            self.wfile.write(b'{"type":"error","error":{"type":"overloaded_error"}}')
            return
        if self.headers.get("x-api-key") != "sk-test":
            self.send_response(401); self.end_headers(); self.wfile.write(b'{"error":"bad key"}'); return
        out = dict(type="message", content=[dict(type="text", text="Second")], stop_reason="end_turn")
        data = json.dumps(out).encode()
        self.send_response(200); self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture()
def server():
    srv = HTTPServer(("127.0.0.1", 0), _Fake)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    _Fake.log, _Fake.fail_first = [], 0
    yield f"http://127.0.0.1:{srv.server_port}/v1/messages"
    srv.shutdown()


def test_anthropic_judge_request_and_parse(server):
    c = AnthropicClient("sk-test", url=server)
    j = AnthropicJudge(c)
    r = j.pairwise("What is 2 + 2?", "4", "5")
    assert r["verdict"] == "second"
    req = _Fake.log[-1]
    assert req["headers"]["x-api-key"] == "sk-test" and req["headers"]["anthropic-version"] == "2023-06-01"
    assert req["body"]["model"] == "claude-sonnet-5-5" and req["body"]["temperature"] == 0.0
    assert "4" in req["body"]["messages"][0]["content"] and "sk-test" not in repr(c)


def test_client_retries_overloaded_then_succeeds(server):
    _Fake.fail_first = 2
    assert AnthropicClient("sk-test", url=server).message("m", "hi") == "Second" and len(_Fake.log) == 3


def test_client_error_is_clear_and_keyless(server):
    with pytest.raises(JudgeError) as e:
        AnthropicClient("sk-wrong", url=server, max_retries=0).message("m", "hi")
    assert "401" in str(e.value) and "sk-wrong" not in str(e.value)


# ------------------------------------------------------------- the stub and the protocol
def _pairs(n, seed=0):
    rng = random.Random(seed)
    return [dict(id=str(i), question=f"q{i}", a="x " * rng.randint(1, 20) + f"a{i}", b="y " * rng.randint(1, 20) + f"b{i}")
            for i in range(n)]


def test_stub_is_order_invariant_without_position_bias():
    res = judge_both_orders(StubJudge(gamma=0.1, seed=3), _pairs(200))
    assert all(r["chosen1"] == r["chosen2"] for r in res)


def test_stub_position_bias_decides_close_pairs():
    j = StubJudge(position_bias=1.0, seed=3)
    pairs = _pairs(500)
    pf = position_flip(judge_both_orders(j, pairs))
    pred = sum(abs(j.latent(p["question"], p["a"], p["b"])) < 1.0 for p in pairs) / len(pairs)
    assert pf["f"] == pytest.approx(pred) and pf["pi1"] > 0.5 and set(pf["patterns"]) <= {"consistent", "first slot both times"}


def test_length_fit_recovers_planted_gamma():
    pairs = _pairs(3000, seed=1)
    for p in pairs:
        p["meta_a"], p["meta_b"] = dict(side="a"), dict(side="b")
    j = StubJudge(quality=lambda q, s, m: 0.275 if m.get("side") == "a" else 0.0, quality_scale=2.0, gamma=0.065, seed=1)
    pf = position_flip(judge_both_orders(j, pairs))
    y = [1.0 if c == "a" else 0.0 if c == "b" else 0.5 for c in pf["debiased"]]
    fit = length_controlled(y, [len(p["a"].split()) - len(p["b"].split()) for p in pairs])
    assert abs(fit["gamma"] - 0.065) < 3 * fit["se_gamma"] and abs(fit["alpha"] - 0.55) < 3 * fit["se_alpha"]


def test_length_fit_handles_no_length_variation():
    fit = length_controlled([1, 0, 0.5, 1], [0, 0, 0, 0])
    assert fit["se_gamma"] != fit["se_gamma"] and fit["W_lc"] == pytest.approx(0.625, abs=1e-6)


# --------------------------------------------------------------- the chapter's worked numbers
def test_step10_example():
    rows = ([dict(slot1="first", slot2="second", chosen1="a", chosen2="a")] * 12 +           # consistent: GRPO (a)
            [dict(slot1="second", slot2="first", chosen1="b", chosen2="b")] * 14 +           # consistent: DPO (b)
            [dict(slot1="first", slot2="first", chosen1="a", chosen2="b")] * 11 +
            [dict(slot1="second", slot2="second", chosen1="b", chosen2="a")] * 3)
    pf = position_flip(rows)
    assert (pf["f"], pf["pi1"], round(pf["b"], 2), pf["W_a"]) == (0.35, 0.60, 0.10, 0.475)
    assert (pf["W_a_if_a_always_first"], pf["W_a_if_b_always_first"]) == (0.575, 0.375)


def test_step11_example():
    assert round(sigmoid(0.55 - 0.065 * 10), 3) == 0.475 and round(sigmoid(0.55), 3) == 0.634


def test_step12_and_13_examples():
    human = ["tie"] * 30 + ["own"] * 5 + ["other"] * 5
    judge = (["own"] * 15 + ["tie"] * 6 + ["other"] * 9 + ["own"] * 4 + ["tie"] + ["own"] + ["other"] * 4)
    sp = self_preference(human, judge)
    assert sp["sp"] == pytest.approx(0.20) and round(sp["p"], 2) == 0.31
    k = cohen_kappa(human, judge, ["tie", "own", "other"])
    assert k["p_o"] == pytest.approx(0.35) and k["p_e"] == pytest.approx(0.234375) and round(k["kappa"], 3) == 0.151
    const = cohen_kappa(human, ["tie"] * 40, ["tie", "own", "other"])
    assert const["p_o"] == 0.75 and const["kappa"] == 0.0


def test_step23_kappas():
    p1 = ["pass"] * 36 + ["fail"] * 60
    p2 = ["pass"] * 30 + ["fail"] * 6 + ["pass"] * 8 + ["fail"] * 52
    assert round(cohen_kappa(p1, p2)["kappa"], 3) == 0.692
    j = ["pass"] * 30 + ["pass"] * 9 + ["fail"] * 7 + ["fail"] * 50
    f = ["pass"] * 30 + ["fail"] * 9 + ["pass"] * 7 + ["fail"] * 50
    assert round(cohen_kappa(j, f)["kappa"], 3) == 0.652

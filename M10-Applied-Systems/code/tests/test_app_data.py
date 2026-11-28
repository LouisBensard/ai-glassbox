"""M10 Stage 0 gate: the fetch path, the loader's shape checks, the synthetic stand-in."""
import functools
import http.server
import json
import os
import threading

import pytest

from app import data


def test_synthetic_has_the_service_schema():
    recs = data.synthetic(500, seed=1)
    assert len(recs) == 500
    assert data.check_schema(recs) == dict(n=500, not_object=0, missing_required=0, list_field_not_list=0)
    assert data.synthetic(200, seed=3) == data.synthetic(200, seed=3)  # deterministic
    # the quirks Stage 0 is meant to show are present
    flat = json.dumps(recs)
    assert "\\u00a0" in flat and "million" in flat and "Canada" in flat
    assert any(len(r["Products"]) > 1 for r in recs) and any(not r["ManufacturerCountries"] for r in recs)


def test_load_rejects_the_wrong_shape(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"not": "a list"}))
    with pytest.raises(ValueError):
        data.load(str(p))
    p.write_text(json.dumps([{"Title": "no number or date"}] * 10))
    with pytest.raises(ValueError):
        data.load(str(p))
    p.write_text(json.dumps(data.synthetic(40, 2) + [{"Title": "one bad record"}]))
    assert len(data.load(str(p))) == 41                              # under 5% malformed: kept, the corpus drops it


@pytest.fixture
def server(tmp_path):
    """A local HTTP server standing in for the recall service."""
    root = tmp_path / "srv"
    root.mkdir()
    (root / "good.json").write_text(json.dumps(data.synthetic(30, 4)))
    (root / "bad.json").write_text("<html>maintenance</html>")
    h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
    h.log_message = lambda *a: None
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_fetch_writes_file_and_manifest(server, tmp_path):
    out = tmp_path / "data"
    m = data.fetch(str(out), url=f"{server}/good.json", timeout=10)
    assert m["n_records"] == 30 and m["http_status"] == 200
    assert sorted(os.listdir(out)) == ["fetch_manifest.json", "recalls.json"]   # no .part left behind
    assert len(data.load(str(out / "recalls.json"))) == 30


def test_fetch_leaves_nothing_when_the_body_is_not_records(server, tmp_path):
    out = tmp_path / "data"
    with pytest.raises(ValueError):
        data.fetch(str(out), url=f"{server}/bad.json", timeout=10)
    assert not (out / "recalls.json").exists()


def test_fetch_size_cap(server, tmp_path, monkeypatch):
    monkeypatch.setattr(data, "MAX_BYTES", 100)
    with pytest.raises(RuntimeError, match="exceeded"):
        data.fetch(str(tmp_path / "d"), url=f"{server}/good.json", timeout=10)
    assert not (tmp_path / "d" / "recalls.json").exists()

import json
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from moeviz import trace
from moeviz.server import Engine, create_app
from moeviz.tracer import Finished, TokenRow

# Same hand-made run as in test_trace_tracer.py: 2 tokens, 2 layers, 4 experts, 2 picked.
SCORES = np.array(
    [
        [[5.0, 1.0, 0.0, 3.0], [0.0, 0.0, 9.0, 8.0]],
        [[1.0, 7.0, 6.0, 0.0], [4.0, 0.0, 0.0, 5.0]],
    ]
)
INFO = {
    "model": "tiny/fake", "n_layers": 2, "n_experts": 4, "top_k": 2,
    "norm_topk_prob": False, "expert_bytes": 1000,
}


def two_token_run(prompt, max_tokens):
    yield TokenRow(0, "prompt", "Hi", 11, SCORES[0])
    yield TokenRow(1, "gen", " there", 12, SCORES[1])
    yield Finished("length", 50.0, 400.0)


def serve(tmp_path, load="default", generate=two_token_run):
    """A client on an app whose engine uses `generate` in place of a real model."""
    if load == "default":
        load = lambda: (INFO, generate)  # noqa: E731
    client = TestClient(create_app(tmp_path, Engine(tmp_path, load)))
    return client


def wait_for(client, state, timeout=5):
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = client.get("/api/status").json()
        if status["state"] == state:
            return status
        time.sleep(0.01)
    raise AssertionError(f"engine never became {state!r}; last status: {status}")


def run(client, prompt="Hi", **body):
    response = client.post("/api/generate", json={"prompt": prompt, **body})
    events = [json.loads(line) for line in response.text.splitlines() if line]
    return response, events


def test_generate_streams_start_then_each_token_then_done(tmp_path):
    client = serve(tmp_path)
    wait_for(client, "ready")

    response, events = run(client, "Hi", max_tokens=1)

    assert response.status_code == 200
    assert [e["type"] for e in events] == ["start", "token", "token", "done"]
    assert events[0]["meta"]["prompt"] == "Hi"
    assert events[0]["meta"]["n_experts"] == 4
    first = events[1]
    assert (first["index"], first["kind"], first["text"], first["id"]) == (0, "prompt", "Hi", 11)
    assert first["topk"] == [[0, 3], [2, 3]]
    assert first["weights"][1] == pytest.approx([0.7309, 0.2689], abs=1e-3)
    assert events[2]["topk"] == [[1, 2], [3, 0]]


def test_a_finished_run_is_saved_and_can_be_reopened(tmp_path):
    client = serve(tmp_path)
    wait_for(client, "ready")
    _, events = run(client, "Hi")

    listed = client.get("/api/traces").json()
    reopened = client.get(f"/api/traces/{events[-1]['id']}").json()

    assert [t["prompt"] for t in listed] == ["Hi"]
    assert listed[0]["id"] == events[-1]["id"]
    assert [t["text"] for t in reopened["tokens"]] == ["Hi", " there"]
    assert reopened["topk"] == [[[0, 3], [2, 3]], [[1, 2], [3, 0]]]
    assert reopened["meta"]["finish_reason"] == "length"
    assert reopened["meta"]["gen_tps"] == 50.0


def test_a_second_run_is_refused_while_one_is_in_progress(tmp_path):
    release = threading.Event()

    def slow_run(prompt, max_tokens):
        yield TokenRow(0, "prompt", "Hi", 11, SCORES[0])
        release.wait(5)
        yield Finished("length", 1.0, 1.0)

    client = serve(tmp_path, generate=slow_run)
    wait_for(client, "ready")
    first = threading.Thread(target=run, args=(client,))
    first.start()
    try:
        deadline = time.time() + 5
        while not client.get("/api/status").json()["busy"] and time.time() < deadline:
            time.sleep(0.01)

        response, _ = run(client)

        assert response.status_code == 409
    finally:
        release.set()
        first.join()
    assert client.get("/api/status").json()["busy"] is False


def test_generate_is_refused_until_the_model_has_loaded(tmp_path):
    loaded = threading.Event()

    def slow_load():
        loaded.wait(5)
        return INFO, two_token_run

    client = serve(tmp_path, load=slow_load)
    try:
        assert client.get("/api/status").json()["state"] == "loading"
        assert run(client)[0].status_code == 503
    finally:
        loaded.set()
    wait_for(client, "ready")
    assert run(client)[0].status_code == 200


def test_status_explains_a_model_that_failed_to_load(tmp_path):
    def broken_load():
        raise RuntimeError("no weights on disk")

    client = serve(tmp_path, load=broken_load)

    status = wait_for(client, "error")

    assert "no weights on disk" in status["detail"]
    assert run(client)[0].status_code == 503


def test_without_a_model_saved_runs_still_open(tmp_path):
    saved = trace.save_trace(tmp_path, {**INFO, "prompt": "earlier", "max_tokens": 1},
                             [{"text": "Hi", "id": 11, "kind": "prompt"}], SCORES[:1])
    client = serve(tmp_path, load=None)

    assert client.get("/api/status").json()["state"] == "disabled"
    assert [t["id"] for t in client.get("/api/traces").json()] == [saved["id"]]
    assert client.get(f"/api/traces/{saved['id']}").json()["topk"] == [[[0, 3], [2, 3]]]
    assert run(client)[0].status_code == 503


def test_status_names_the_loaded_model(tmp_path):
    client = serve(tmp_path)

    status = wait_for(client, "ready")

    assert status["model"]["model"] == "tiny/fake"
    assert status["model"]["expert_bytes"] == 1000


@pytest.mark.parametrize("body", [{"prompt": "   "}, {"prompt": "Hi", "max_tokens": 0}, {}])
def test_requests_that_cannot_run_are_rejected(tmp_path, body):
    client = serve(tmp_path)
    wait_for(client, "ready")

    assert client.post("/api/generate", json=body).status_code == 422
    assert client.get("/api/traces").json() == []


def test_an_unknown_run_is_not_found(tmp_path):
    client = serve(tmp_path)

    assert client.get("/api/traces/20260101-000000-000000").status_code == 404


def test_a_failure_while_generating_is_reported_and_the_engine_recovers(tmp_path):
    attempts = []

    def fails_once(prompt, max_tokens):
        attempts.append(prompt)
        yield TokenRow(0, "prompt", "Hi", 11, SCORES[0])
        if len(attempts) == 1:
            raise RuntimeError("ran out of memory")
        yield Finished("length", 1.0, 1.0)

    client = serve(tmp_path, generate=fails_once)
    wait_for(client, "ready")

    _, events = run(client)

    assert events[-1]["type"] == "error"
    assert "ran out of memory" in events[-1]["message"]
    assert client.get("/api/traces").json() == []  # a broken run is not saved
    _, retry = run(client)
    assert retry[-1]["type"] == "done"


def test_the_viewer_page_is_served_at_the_root(tmp_path):
    client = serve(tmp_path, load=None)

    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")

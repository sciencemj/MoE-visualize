"""Local web server: runs the model on its own thread, streams routing live, serves saved runs."""

import argparse
import json
import queue
import threading
import webbrowser
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from .trace import list_traces, load_trace, save_trace, select_topk

DEFAULT_MODEL = "mlx-community/OLMoE-1B-7B-0125-Instruct-4bit"
WEB = Path(__file__).parent / "web"


class Busy(Exception):
    pass


class NotReady(Exception):
    pass


class Engine:
    """Owns the model. MLX expects a model to be used from the thread that loaded it, so loading
    and every generation happen on this one thread; requests reach it through queues.

    `load()` returns (info, generate): `info` describes the model (model, n_layers, n_experts,
    top_k, norm_topk_prob, expert_bytes) and `generate(prompt, max_tokens)` yields token rows
    followed by a finish record, as tracer.trace_generation does. `load=None` means no model:
    saved runs can still be viewed.
    """

    def __init__(self, traces_dir, load):
        self._traces_dir = Path(traces_dir)
        self._state, self._detail = ("loading", "") if load else ("disabled", "started without a model")
        self._info = None
        self._busy = False
        self._lock = threading.Lock()
        self._jobs = queue.Queue()
        if load:
            threading.Thread(target=self._run, args=(load,), daemon=True).start()

    def status(self):
        return {"state": self._state, "detail": self._detail, "busy": self._busy, "model": self._info}

    def start(self, prompt, max_tokens):
        """Begin a run. Returns a queue of events, ending with None."""
        with self._lock:
            if self._state != "ready":
                raise NotReady(self._detail or f"model is {self._state}")
            if self._busy:
                raise Busy()
            self._busy = True
        events = queue.Queue()
        self._jobs.put((prompt, max_tokens, events))
        return events

    def _run(self, load):
        try:
            self._info, generate = load()
        except Exception as error:
            self._state, self._detail = "error", f"{type(error).__name__}: {error}"
            return
        self._state = "ready"
        while True:
            self._work(generate, *self._jobs.get())

    def _work(self, generate, prompt, max_tokens, events):
        meta = {**self._info, "prompt": prompt, "max_tokens": max_tokens}
        events.put({"type": "start", "meta": meta})
        tokens, scores = [], []
        try:
            for item in generate(prompt, max_tokens):
                if hasattr(item, "finish_reason"):
                    meta.update(finish_reason=item.finish_reason, gen_tps=round(item.gen_tps, 1),
                                prompt_tps=round(item.prompt_tps, 1))
                    continue
                ids, weights = select_topk(item.scores, meta["top_k"], meta["norm_topk_prob"])
                tokens.append({"text": item.text, "id": int(item.token_id), "kind": item.kind})
                scores.append(item.scores)
                events.put({"type": "token", "index": int(item.index), **tokens[-1],
                            "topk": ids.tolist(), "weights": np.round(weights, 4).tolist()})
            saved = save_trace(self._traces_dir, meta, tokens, np.stack(scores))
            events.put({"type": "done", "id": saved["id"], "meta": saved["meta"]})
        except Exception as error:  # a failed run is reported to the viewer and not saved
            events.put({"type": "error", "message": f"{type(error).__name__}: {error}"})
        finally:
            self._busy = False
            events.put(None)


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = Field(200, ge=1, le=4000)

    @field_validator("prompt")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("prompt is empty")
        return value


def create_app(traces_dir, engine):
    app = FastAPI(title="moeviz")

    @app.get("/api/status")
    def status():
        return engine.status()

    @app.post("/api/generate")
    def generate(request: GenerateRequest):
        try:
            events = engine.start(request.prompt, request.max_tokens)
        except NotReady as error:
            raise HTTPException(503, str(error))
        except Busy:
            raise HTTPException(409, "a run is already in progress")

        def lines():
            while (event := events.get()) is not None:
                yield json.dumps(event, ensure_ascii=False) + "\n"

        return StreamingResponse(lines(), media_type="application/x-ndjson")

    @app.get("/api/traces")
    def traces():
        return list_traces(traces_dir)

    @app.get("/api/traces/{trace_id}")
    def one_trace(trace_id: str):
        try:
            return load_trace(traces_dir, trace_id)
        except KeyError:
            raise HTTPException(404, "no such run")

    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app


def load_model(model_id):
    """Runs on the engine thread. MLX is imported here so saved runs can be viewed without it."""
    from mlx_lm import load

    from . import tracer

    model, tokenizer = load(model_id)
    taps = tracer.install_taps(model)
    info = {
        "model": model_id, "n_layers": taps.n_layers, "n_experts": taps.n_experts, "top_k": taps.top_k,
        "norm_topk_prob": taps.norm_topk_prob, "expert_bytes": tracer.expert_bytes(model),
    }
    return info, lambda prompt, max_tokens: tracer.trace_generation(model, tokenizer, taps, prompt, max_tokens)


def main():
    parser = argparse.ArgumentParser(
        prog="moeviz", description="Watch which experts a Mixture-of-Experts model routes each token through.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="mlx-lm model to load (default: %(default)s)")
    parser.add_argument("--no-model", action="store_true", help="do not load a model; only view saved runs")
    parser.add_argument("--traces", type=Path, default=Path("traces"), help="where runs are saved (default: ./traces)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="do not open the viewer in a browser")
    args = parser.parse_args()

    engine = Engine(args.traces, None if args.no_model else lambda: load_model(args.model))
    url = f"http://127.0.0.1:{args.port}"
    print(f"moeviz: {url}  (runs saved in {args.traces}/)")
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    uvicorn.run(create_app(args.traces, engine), host="127.0.0.1", port=args.port, log_level="warning")

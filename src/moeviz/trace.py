"""The saved record of one run: which experts each token was routed through.

A run is two files in the traces directory, named by its id:
  <id>.json  what the viewer loads: meta, tokens, and per token per layer the chosen experts + weights
  <id>.npz   router scores for every expert (`scores`, [tokens, layers, experts]), kept for later analysis
"""

import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np

_ID = re.compile(r"\d{8}-\d{6}-\d{6}")


def select_topk(scores, k, norm_topk_prob=False):
    """Pick experts the way the model does: softmax over all experts, keep the k largest.

    scores: [..., experts] router logits. Returns (ids, weights), both [..., k], best first.
    """
    scores = np.asarray(scores, dtype=np.float64)
    shifted = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probs = shifted / shifted.sum(axis=-1, keepdims=True)
    ids = np.argsort(-scores, axis=-1, kind="stable")[..., :k]
    weights = np.take_along_axis(probs, ids, axis=-1)
    if norm_topk_prob:
        weights = weights / weights.sum(axis=-1, keepdims=True)
    return ids, weights


def save_trace(traces_dir, meta, tokens, scores):
    """Write one run. scores: [tokens, layers, experts]. Returns the viewer payload, including its id."""
    traces_dir = Path(traces_dir)
    traces_dir.mkdir(parents=True, exist_ok=True)
    scores = np.asarray(scores)
    ids, weights = select_topk(scores, meta["top_k"], meta.get("norm_topk_prob", False))
    now = datetime.now()
    payload = {
        "id": now.strftime("%Y%m%d-%H%M%S-%f"),
        "meta": {**meta, "created": now.isoformat(timespec="seconds")},
        "tokens": tokens,
        "topk": ids.tolist(),
        "weights": np.round(weights, 4).tolist(),
    }
    np.savez_compressed(traces_dir / f"{payload['id']}.npz", scores=scores.astype(np.float16))
    # The .json goes last: its presence is what makes the run show up in the list.
    (traces_dir / f"{payload['id']}.json").write_text(json.dumps(payload, ensure_ascii=False))
    return payload


def list_traces(traces_dir):
    """One summary per saved run, newest first. Files that cannot be read are left out."""
    summaries = []
    for path in sorted(Path(traces_dir).glob("*.json"), reverse=True):
        try:
            payload = json.loads(path.read_text())
            meta, topk = payload["meta"], np.asarray(payload["topk"])
            summaries.append({
                "id": payload["id"],
                "created": meta["created"],
                "model": meta["model"],
                "prompt": meta["prompt"],
                "n_tokens": len(payload["tokens"]),
                "n_prompt": sum(t["kind"] == "prompt" for t in payload["tokens"]),
                "touched": sum(len(np.unique(topk[:, layer])) for layer in range(topk.shape[1])),
                "total_experts": meta["n_layers"] * meta["n_experts"],
            })
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            continue
    return summaries


def load_trace(traces_dir, trace_id):
    """The viewer payload for one run. KeyError if there is no such run."""
    path = Path(traces_dir) / f"{trace_id}.json"
    if not _ID.fullmatch(trace_id) or not path.is_file():
        raise KeyError(trace_id)
    return json.loads(path.read_text())

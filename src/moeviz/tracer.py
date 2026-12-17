"""Capture router scores from an mlx-lm Mixture-of-Experts model while it generates.

Works on models whose every layer has `mlp.gate` (the router), `mlp.num_experts` and `mlp.top_k`,
which is how mlx-lm builds OLMoE. The router's output is the score of every expert for every
token; the model then runs the top-k of them. We keep the scores and leave the model untouched.
"""

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm import stream_generate


class UnsupportedModel(Exception):
    pass


@dataclass
class TokenRow:
    index: int  # position in the whole sequence, prompt first
    kind: str  # "prompt" or "gen"
    text: str
    token_id: int
    scores: np.ndarray  # [layers, experts] router scores when this token went through the model


@dataclass
class Finished:
    finish_reason: str  # "stop" (end of sequence) or "length" (max_tokens reached)
    gen_tps: float
    prompt_tps: float


class _GateTap(nn.Module):
    """Stands in for a layer's router: passes the call through and hands the scores to `record`."""

    def __init__(self, gate, layer, record):
        super().__init__()
        self.gate = gate
        self.layer = layer
        self.record = record

    def __call__(self, x):
        scores = self.gate(x)
        self.record(self.layer, scores)
        return scores


class Taps:
    def __init__(self, n_layers, n_experts, top_k, norm_topk_prob):
        self.n_layers = n_layers
        self.n_experts = n_experts
        self.top_k = top_k
        self.norm_topk_prob = norm_topk_prob
        self._pending = []  # (layer, scores) in the order the routers ran

    def _record(self, layer, scores):
        self._pending.append((layer, scores))

    def clear(self):
        self._pending.clear()

    def drain(self):
        """Forward passes completed since the last call, oldest first, each [tokens, layers, experts]."""
        passes = []
        while len(self._pending) >= self.n_layers:
            one_pass, self._pending = self._pending[: self.n_layers], self._pending[self.n_layers :]
            if [layer for layer, _ in one_pass] != list(range(self.n_layers)):
                raise RuntimeError("routers ran out of layer order; captured scores cannot be lined up")
            passes.append(np.stack(
                [np.array(s.reshape(-1, self.n_experts).astype(mx.float32)) for _, s in one_pass], axis=1
            ))
        return passes


def install_taps(model):
    """Wrap every layer's router so its scores are captured. Call once per loaded model."""
    blocks = [getattr(layer, "mlp", None) for layer in getattr(model, "layers", [])]
    if not blocks or not all(hasattr(b, a) for b in blocks for a in ("gate", "num_experts", "top_k")):
        raise UnsupportedModel(
            "This model is not laid out the way moeviz expects: every layer needs mlp.gate, "
            "mlp.num_experts and mlp.top_k (as in mlx-lm's OLMoE)."
        )
    first = blocks[0]
    taps = Taps(len(blocks), first.num_experts, first.top_k, bool(getattr(first, "norm_topk_prob", False)))
    for layer, block in enumerate(blocks):
        block.gate = _GateTap(block.gate, layer, taps._record)
    return taps


def expert_bytes(model):
    """Memory taken by the weights of one expert (they are all the same size)."""
    block = model.layers[0].mlp
    total = sum(v.nbytes for name, v in tree_flatten(block.parameters()) if not name.startswith("gate."))
    return total // block.num_experts


def token_text(tokenizer, ids, i):
    """The text token i adds to what came before it.

    A character can be split across tokens; its bytes decode to U+FFFD until the last one
    arrives. Those are held back, so the character appears whole on the token that completes
    it and anything else the earlier tokens carried (a leading space, say) is still shown.
    """
    start = max(0, i - 8)
    before = tokenizer.decode(ids[start:i]).rstrip("�")
    after = tokenizer.decode(ids[start : i + 1]).rstrip("�")
    return after[len(before):] if after.startswith(before) else tokenizer.decode(ids[i : i + 1])


def trace_generation(model, tokenizer, taps, prompt, max_tokens):
    """Generate from `prompt`, yielding a TokenRow for each prompt token, then each generated
    token as it is produced, then one Finished."""
    if tokenizer.has_chat_template:
        ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True)
    else:
        ids = tokenizer.encode(prompt)
    ids = list(tokenizer.encode(ids) if isinstance(ids, str) else ids)
    if not ids:
        raise ValueError("the prompt produced no tokens")

    taps.clear()
    scores, gen_ids, sent, last = [], [], 0, None

    def row(index, kind, text, token_id):
        if index >= len(scores):
            raise RuntimeError(f"no router scores were captured for token {index}")
        return TokenRow(index, kind, text, token_id, scores[index])

    for last in stream_generate(model, tokenizer, ids, max_tokens=max_tokens):
        for one_pass in taps.drain():
            scores.extend(one_pass)
        while sent < len(ids):
            yield row(sent, "prompt", token_text(tokenizer, ids, sent), ids[sent])
            sent += 1
        if last.finish_reason != "stop":  # on "stop" the token is end-of-sequence, not output
            gen_ids.append(last.token)
            yield row(len(ids) + len(gen_ids) - 1, "gen", token_text(tokenizer, gen_ids, len(gen_ids) - 1), last.token)
    yield Finished(last.finish_reason, last.generation_tps, last.prompt_tps)

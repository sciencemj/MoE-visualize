import json

import numpy as np
import pytest

from moeviz import trace

# Two tokens, two layers, four experts, two picked per layer. Scores chosen by hand so the
# winners are obvious: token 0 -> layer 0 picks experts 0 then 3, layer 1 picks 2 then 3;
# token 1 -> layer 0 picks 1 then 2, layer 1 picks 3 then 0.
SCORES = np.array(
    [
        [[5.0, 1.0, 0.0, 3.0], [0.0, 0.0, 9.0, 8.0]],
        [[1.0, 7.0, 6.0, 0.0], [4.0, 0.0, 0.0, 5.0]],
    ]
)
TOPK = [[[0, 3], [2, 3]], [[1, 2], [3, 0]]]
TOKENS = [
    {"text": "Hi", "id": 11, "kind": "prompt"},
    {"text": " there", "id": 12, "kind": "gen"},
]


def meta(**over):
    return {
        "model": "tiny/model", "prompt": "Hi", "n_layers": 2, "n_experts": 4, "top_k": 2,
        "norm_topk_prob": False, "expert_bytes": 1000, "max_tokens": 1, **over,
    }


# ---- picking experts from router scores ---------------------------------------------------


def test_select_topk_returns_highest_scores_first_with_their_softmax_share():
    ids, weights = trace.select_topk(np.array([[0.1, 2.0, -1.0, 3.0, 0.5]]), k=2)

    assert ids.tolist() == [[3, 1]]
    # softmax over all five scores, read off at experts 3 and 1
    assert weights[0] == pytest.approx([0.65647, 0.24150], abs=1e-4)


def test_select_topk_rescales_weights_to_one_when_the_model_normalises():
    _, weights = trace.select_topk(np.array([[0.1, 2.0, -1.0, 3.0, 0.5]]), k=2, norm_topk_prob=True)

    assert weights[0] == pytest.approx([0.73106, 0.26894], abs=1e-4)


# ---- saving and reopening a run ------------------------------------------------------------


def test_saved_trace_reopens_with_tokens_and_chosen_experts(tmp_path):
    saved = trace.save_trace(tmp_path, meta(), TOKENS, SCORES)

    loaded = trace.load_trace(tmp_path, saved["id"])

    assert loaded["tokens"] == TOKENS
    assert loaded["topk"] == TOPK
    assert loaded["meta"]["model"] == "tiny/model"
    assert loaded["meta"]["expert_bytes"] == 1000


def test_saved_weights_line_up_with_the_chosen_experts(tmp_path):
    saved = trace.save_trace(tmp_path, meta(), TOKENS, SCORES)

    # token 0, layer 1: scores [0, 0, 9, 8] -> expert 2 gets e^9 / (e^9 + e^8 + 2)
    assert saved["weights"][0][1] == pytest.approx([0.73093, 0.26889], abs=1e-4)


def test_scores_for_every_expert_are_kept_beside_the_trace(tmp_path):
    saved = trace.save_trace(tmp_path, meta(), TOKENS, SCORES)

    kept = np.load(tmp_path / f"{saved['id']}.npz")["scores"]

    assert kept.shape == (2, 2, 4)
    assert kept.astype(float).tolist() == SCORES.tolist()


def test_list_traces_is_newest_first_and_counts_experts_ever_used(tmp_path):
    first = trace.save_trace(tmp_path, meta(prompt="first"), TOKENS, SCORES)
    second = trace.save_trace(tmp_path, meta(prompt="second"), TOKENS, SCORES)

    listed = trace.list_traces(tmp_path)

    assert [t["id"] for t in listed] == [second["id"], first["id"]]
    assert listed[0]["prompt"] == "second"
    assert listed[0]["n_tokens"] == 2
    assert listed[0]["n_prompt"] == 1
    # layer 0 used experts {0, 3, 1, 2}; layer 1 used {2, 3, 0}
    assert listed[0]["touched"] == 7
    assert listed[0]["total_experts"] == 8


def test_list_traces_skips_files_it_cannot_read(tmp_path):
    good = trace.save_trace(tmp_path, meta(), TOKENS, SCORES)
    (tmp_path / "20000101-000000-000000.json").write_text("{not json")

    assert [t["id"] for t in trace.list_traces(tmp_path)] == [good["id"]]


def test_list_traces_on_a_missing_directory_is_empty(tmp_path):
    assert trace.list_traces(tmp_path / "nothing-here") == []


def test_load_trace_refuses_ids_that_point_outside_the_directory(tmp_path):
    traces = tmp_path / "traces"
    traces.mkdir()
    (tmp_path / "secret.json").write_text(json.dumps({"private": True}))

    with pytest.raises(KeyError):
        trace.load_trace(traces, "../secret")


def test_load_trace_unknown_id_raises_keyerror(tmp_path):
    with pytest.raises(KeyError):
        trace.load_trace(tmp_path, "20260101-000000-000000")


# ---- capturing router scores from a model ---------------------------------------------------
# These use mlx-lm's real OLMoE implementation with tiny random weights, and a real tokenizer
# over a 20-word vocabulary, so the generation loop under test is the one production runs.

import types  # noqa: E402

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
from mlx_lm.models import olmoe  # noqa: E402
from mlx_lm.tokenizer_utils import TokenizerWrapper  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

from moeviz import tracer  # noqa: E402

WORDS = ["<eos>", "<unk>", "a", "b", "c", "u", "s"] + [f"w{i}" for i in range(7, 20)]
END = 0  # id of <eos>


class TinyModel(olmoe.Model):
    """2 layers, 6 experts, 2 picked per token. Never predicts end-of-sequence, except on
    forward pass number `eos_at_call`, where it always does."""

    def __init__(self, eos_at_call=None):
        mx.random.seed(0)
        super().__init__(olmoe.ModelArgs(
            model_type="olmoe", hidden_size=16, num_hidden_layers=2, intermediate_size=8,
            num_attention_heads=2, rms_norm_eps=1e-5, vocab_size=len(WORDS),
            num_experts=6, num_experts_per_tok=2,
        ))
        self.calls = 0
        self.eos_at_call = eos_at_call

    def __call__(self, inputs, cache=None):
        self.calls += 1
        logits = super().__call__(inputs, cache=cache)
        push = 1e9 if self.calls == self.eos_at_call else -1e9
        return logits + push * (mx.arange(logits.shape[-1]) == END)


def tiny_tokenizer(chat_template=None):
    tk = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    hf = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<eos>", unk_token="<unk>")
    hf.chat_template = chat_template
    return TokenizerWrapper(hf)


def generate(model, tokenizer, prompt, max_tokens):
    taps = tracer.install_taps(model)
    *rows, finished = tracer.trace_generation(model, tokenizer, taps, prompt, max_tokens)
    return taps, rows, finished


def test_taps_capture_a_score_for_every_expert_at_every_token_and_layer():
    model = TinyModel()
    taps = tracer.install_taps(model)

    model(mx.array([[2, 3, 4]]))
    (scores,) = taps.drain()

    assert scores.shape == (3, 2, 6)  # tokens, layers, experts
    assert (taps.n_layers, taps.n_experts, taps.top_k, taps.norm_topk_prob) == (2, 6, 2, False)


def test_captured_scores_name_the_experts_the_model_actually_ran():
    model = TinyModel()
    taps = tracer.install_taps(model)
    ran = []  # the expert ids each layer's expert block was really handed

    def spy_on(block):
        inner = block.switch_mlp
        block.switch_mlp = lambda x, indices: (ran.append(np.array(indices)), inner(x, indices))[1]

    for layer in model.layers:
        spy_on(layer.mlp)

    model(mx.array([[2, 3, 4, 5]]))
    (scores,) = taps.drain()
    ids, _ = trace.select_topk(scores, taps.top_k)

    for layer in range(2):
        assert np.sort(ids[:, layer], axis=-1).tolist() == np.sort(ran[layer], axis=-1).tolist()


def test_taps_leave_the_models_output_unchanged():
    model = TinyModel()
    tokens = mx.array([[2, 3, 4]])
    before = np.array(model(tokens))

    tracer.install_taps(model)

    assert np.allclose(np.array(model(tokens)), before)


def test_drain_hands_each_forward_pass_over_once():
    model = TinyModel()
    taps = tracer.install_taps(model)

    model(mx.array([[2, 3]]))
    model(mx.array([[4]]))

    assert [p.shape[0] for p in taps.drain()] == [2, 1]
    assert taps.drain() == []


def test_install_taps_refuses_a_model_without_an_expert_router():
    dense = types.SimpleNamespace(layers=[types.SimpleNamespace(mlp=nn.Linear(4, 4))])

    with pytest.raises(tracer.UnsupportedModel):
        tracer.install_taps(dense)


def test_expert_bytes_is_the_weight_size_of_one_expert():
    # per expert: gate_proj 8x16 + up_proj 8x16 + down_proj 16x8 = 384 float32 values
    assert tracer.expert_bytes(TinyModel()) == 384 * 4


def test_generation_yields_a_row_per_prompt_token_then_per_generated_token():
    _, rows, finished = generate(TinyModel(), tiny_tokenizer(), "a b c", max_tokens=4)

    assert [r.kind for r in rows] == ["prompt"] * 3 + ["gen"] * 4
    assert [r.index for r in rows] == [0, 1, 2, 3, 4, 5, 6]
    assert [r.token_id for r in rows[:3]] == [2, 3, 4]
    assert all(r.scores.shape == (2, 6) for r in rows)
    assert finished.finish_reason == "length"


def test_each_row_holds_the_scores_from_feeding_its_own_token():
    model = TinyModel()
    taps, rows, _ = generate(model, tiny_tokenizer(), "a b c", max_tokens=4)

    # Independent route to the same numbers: one plain forward pass over the finished sequence.
    # MLX's cached token-by-token attention and its full-sequence attention agree only to about
    # 1e-3, so the tolerance is loose; scores of neighbouring tokens differ by far more than that.
    model(mx.array([[r.token_id for r in rows]]))
    (whole,) = taps.drain()
    captured = np.stack([r.scores for r in rows])

    assert np.allclose(captured, whole, atol=1e-2)
    assert not np.allclose(captured[1:], whole[:-1], atol=1e-2)  # an off-by-one would not pass


def test_rows_carry_the_text_of_their_own_token():
    _, rows, _ = generate(TinyModel(), tiny_tokenizer(), "a b c", max_tokens=3)

    assert [r.text for r in rows[:3]] == ["a", " b", " c"]
    assert [r.text.strip() for r in rows[3:]] == [WORDS[r.token_id] for r in rows[3:]]


class ByteTokenizer:
    """Decodes the way a byte-level BPE tokenizer does: every id is a run of bytes, and a
    character whose bytes have not all arrived yet comes out as U+FFFD."""

    def __init__(self, pieces):
        self.pieces = pieces

    def decode(self, ids):
        return b"".join(self.pieces[i] for i in ids).decode("utf-8", errors="replace")


def test_text_split_across_tokens_is_neither_lost_nor_shown_broken():
    # "서울 부" where 울 arrives in two tokens and the space shares a token with the first byte of 부
    tok = ByteTokenizer(["서".encode(), b"\xec\x9a", b"\xb8", b" \xeb", b"\xb6\x80"])
    ids = [0, 1, 2, 3, 4]

    texts = [tracer.token_text(tok, ids, i) for i in range(5)]

    assert texts == ["서", "", "울", " ", "부"]


def test_generation_stops_at_end_of_sequence_without_a_row_for_the_end_token():
    # Forward passes: 1 = first two prompt tokens, 2 = last prompt token (predicts gen 0),
    # 3 predicts gen 1, 4 predicts gen 2 -- which is forced to be end-of-sequence.
    _, rows, finished = generate(TinyModel(eos_at_call=4), tiny_tokenizer(), "a b c", max_tokens=10)

    assert [r.kind for r in rows] == ["prompt"] * 3 + ["gen"] * 2
    assert END not in [r.token_id for r in rows]
    assert finished.finish_reason == "stop"


def test_prompt_is_wrapped_in_the_models_chat_template_when_it_has_one():
    template = "{% for m in messages %}u {{ m['content'] }} {% endfor %}{% if add_generation_prompt %}s{% endif %}"

    _, rows, _ = generate(TinyModel(), tiny_tokenizer(template), "a b", max_tokens=1)

    assert [r.token_id for r in rows if r.kind == "prompt"] == [5, 2, 3, 6]  # u a b s


def test_a_prompt_with_no_tokens_is_refused_before_generating():
    model = TinyModel()
    taps = tracer.install_taps(model)

    with pytest.raises(ValueError):
        list(tracer.trace_generation(model, tiny_tokenizer(), taps, "   ", 3))
    assert model.calls == 0


@pytest.mark.model
def test_real_olmoe_trace_names_the_experts_the_model_ran():
    from mlx_lm import load

    model, tok = load("mlx-community/OLMoE-1B-7B-0125-Instruct-4bit")
    taps = tracer.install_taps(model)
    ran = [[] for _ in model.layers]

    def spy_on(block, seen):
        inner = block.switch_mlp
        block.switch_mlp = lambda x, indices: (seen.append(indices), inner(x, indices))[1]

    for layer, seen in zip(model.layers, ran):
        spy_on(layer.mlp, seen)

    *rows, finished = tracer.trace_generation(model, tok, taps, "서울에서 부산까지 가는 방법을 알려줘.", 24)

    assert (taps.n_layers, taps.n_experts, taps.top_k) == (16, 64, 8)
    generated = [r for r in rows if r.kind == "gen"]
    assert len(generated) == 24 and finished.finish_reason == "length"
    # Korean characters span several tokens here; the pieces must add up to the real text.
    assert "".join(r.text for r in generated) == tok.decode([r.token_id for r in generated]).rstrip("\ufffd")
    ids, _ = trace.select_topk(np.stack([r.scores for r in rows]), 8)
    for layer in range(16):
        model_ids = np.concatenate([np.array(i) for i in ran[layer]])[: len(rows)]
        assert np.sort(ids[:, layer], axis=-1).tolist() == np.sort(model_ids, axis=-1).tolist()

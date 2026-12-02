"""CPU tests for ergo_rocm.py, run before spending GPU credits.

A tiny random Ergo (real vocabulary, 8 layers, 16 experts) is written in the native MXFP4 checkpoint format of
Amazon-FMR/Ergo, loaded with `ergo_rocm.load_model`, and compared with the Transformers reference implementation.

    pytest -q test_tiny_ergo.py
"""

from __future__ import annotations

import json
import os
import re

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from transformers import AutoTokenizer, DynamicCache  # noqa: E402
from transformers.models.ergo import ErgoConfig, ErgoForCausalLM  # noqa: E402

import ergo_rocm as er  # noqa: E402

VOCAB = 262144
TOKENIZER = os.environ.get("ERGO_TOKENIZER", "Amazon-FMR/Ergo")

# Tensor names of layers 0-1 and the top level in the published model.safetensors.index.json, with the layer
# number replaced by {i}.
REAL_NAMES = {
    "tok_embeddings.weight", "norm.weight", "output.weight",
    "layers.{i}.attention.k_norm.weight", "layers.{i}.attention.q_norm.weight", "layers.{i}.attention.wo.weight",
    "layers.{i}.attention.wqkv.weight", "layers.{i}.attention_norm.weight", "layers.{i}.ffn_norm.weight",
    "layers.{i}.post_attention_norm.weight", "layers.{i}.post_attention_residual.scale",
    "layers.{i}.post_ffn_norm.weight", "layers.{i}.post_ffn_residual.scale",
    # dense layer 0
    "layers.{i}.feed_forward.down.weight", "layers.{i}.feed_forward.up.weight",
    # MoE layers
    "layers.{i}.feed_forward.down_proj", "layers.{i}.feed_forward.down_proj_scale",
    "layers.{i}.feed_forward.expert_output_norm.scale", "layers.{i}.feed_forward.gate_kernel",
    "layers.{i}.feed_forward.router_bias", "layers.{i}.feed_forward.shared_down_proj",
    "layers.{i}.feed_forward.shared_expert_output_norm.scale", "layers.{i}.feed_forward.shared_up_proj",
    "layers.{i}.feed_forward.up_proj", "layers.{i}.feed_forward.up_proj_scale",
}  # fmt: skip

TO_NATIVE = [
    (r"^model\.embed_tokens\.", "tok_embeddings."),
    (r"^model\.norm\.", "norm."),
    (r"^lm_head\.", "output."),
    (r"^model\.layers\.", "layers."),
    (r"\.input_layernorm\.", ".attention_norm."),
    (r"\.post_attention_layernorm\.", ".post_attention_norm."),
    (r"\.pre_feedforward_layernorm\.", ".ffn_norm."),
    (r"\.post_feedforward_layernorm\.", ".post_ffn_norm."),
    (r"\.attention_residual_gate\.weight$", ".post_attention_residual.scale"),
    (r"\.feedforward_residual_gate\.weight$", ".post_ffn_residual.scale"),
    (r"\.self_attn\.qkv_proj\.", ".attention.wqkv."),
    (r"\.self_attn\.o_proj\.", ".attention.wo."),
    (r"\.self_attn\.q_norm\.", ".attention.q_norm."),
    (r"\.self_attn\.k_norm\.", ".attention.k_norm."),
    (r"\.mlp\.up_proj\.", ".feed_forward.up."),
    (r"\.mlp\.down_proj\.", ".feed_forward.down."),
    (r"\.mlp\.gate\.linear\.weight$", ".feed_forward.gate_kernel"),
    (r"\.mlp\.gate\.e_score_correction_bias$", ".feed_forward.router_bias"),
    (r"\.mlp\.experts\.up_proj$", ".feed_forward.up_proj"),
    (r"\.mlp\.experts\.down_proj$", ".feed_forward.down_proj"),
    (r"\.mlp\.experts\.post_expert_norm\.weight$", ".feed_forward.expert_output_norm.scale"),
    (r"\.mlp\.shared_experts\.up_proj\.weight$", ".feed_forward.shared_up_proj"),
    (r"\.mlp\.shared_experts\.down_proj\.weight$", ".feed_forward.shared_down_proj"),
    (r"\.mlp\.shared_experts\.norm\.weight$", ".feed_forward.shared_expert_output_norm.scale"),
]
NATIVE_TRANSPOSED = ("gate_kernel", "shared_up_proj", "shared_down_proj")


def native_name(name: str) -> str:
    for pattern, repl in TO_NATIVE:
        name = re.sub(pattern, repl, name)
    return name


def mxfp4_quantize(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[..., K] float -> packed [..., K/2] uint8 (low nibble first) and e8m0 scales [..., K/32]."""
    mags = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    g = w.float().unflatten(-1, (-1, 32))
    amax = g.abs().amax(-1, keepdim=True).clamp_min(2.0**-100)
    exp = torch.floor(torch.log2(amax)) - 2  # amax / 2^exp in [4, 8)
    v = (g / torch.exp2(exp)).clamp(-6, 6)
    code = (v.abs().unsqueeze(-1) - mags).abs().argmin(-1) + 8 * (v < 0)
    code = code.flatten(-2).to(torch.uint8)
    packed = code[..., 0::2] | (code[..., 1::2] << 4)
    return packed, (exp.squeeze(-1) + 127).to(torch.uint8)


def tiny_config() -> ErgoConfig:
    return ErgoConfig(
        vocab_size=VOCAB,
        hidden_size=128,
        num_hidden_layers=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        first_dense_intermediate_size=256,
        moe_intermediate_size=64,
        shared_intermediate_size=128,
        num_experts=16,
        num_experts_per_tok=4,
        sliding_window=16,
        max_position_embeddings=4096,
    )


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """Reference model whose experts hold MXFP4-representable values, plus the same weights as a native checkpoint."""
    torch.manual_seed(0)
    config = tiny_config()
    ref = ErgoForCausalLM._from_config(config, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        for name, p in ref.named_parameters():
            if name.endswith("residual_gate.weight"):
                p.copy_(torch.randn_like(p))
            elif "norm" in name:
                p.copy_(torch.empty_like(p).uniform_(0.5, 1.5))
            elif p.ndim >= 2 and "embed" not in name:
                p.copy_(torch.randn_like(p) * p.shape[-2 if "experts" in name else -1] ** -0.5)
        for name, b in ref.named_buffers():
            if name.endswith("e_score_correction_bias"):
                b.copy_(torch.randn_like(b) * 0.1)

    tensors, packed = {}, {}
    with torch.no_grad():
        for name, t in ref.state_dict().items():
            if "rotary_emb" in name:
                continue
            native = native_name(name)
            if native.endswith(("feed_forward.up_proj", "feed_forward.down_proj")):
                # Transformers stores experts as [E, in, out]; the checkpoint stores [E, out, in/2] packed.
                q, s = mxfp4_quantize(t.transpose(1, 2))
                packed[native], packed[native + "_scale"] = q, s
                t.copy_(er.dequant_mxfp4_reference(q, s).transpose(1, 2))
                continue
            if native.endswith(NATIVE_TRANSPOSED):
                t = t.t()
            if native in ("tok_embeddings.weight", "output.weight"):
                t = t.float()
            tensors[native] = t.contiguous().clone()

    ckpt = tmp_path_factory.mktemp("ergo_mxfp4")
    native = {**tensors, **packed}
    names = sorted(native)
    shards = [names[0::3], names[1::3], names[2::3]]
    weight_map = {}
    for i, shard in enumerate(shards):
        fname = f"model-{i + 1:05d}-of-00003.safetensors"
        save_file({n: native[n] for n in shard}, str(ckpt / fname))
        weight_map |= {n: fname for n in shard}
    (ckpt / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    cfg = config.to_dict() | {"quantization_config": {"quant_method": "mxfp4"}}
    (ckpt / "config.json").write_text(json.dumps(cfg))
    return {"config": config, "ref": ref, "ckpt": ckpt, "native": native, "unpacked": tensors}


@pytest.fixture(scope="module")
def loaded(tiny):
    model, config = er.load_model(tiny["ckpt"], ["cpu"], log=lambda *_: None)
    return model, config


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(TOKENIZER)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


# --------------------------------------------------------------------------------------------------


def test_native_names_match_published_index(tiny):
    got = {re.sub(r"^layers\.\d+\.", "layers.{i}.", n) for n in tiny["native"]}
    assert got == REAL_NAMES


def test_dequant_bit_exact():
    g = torch.Generator().manual_seed(1)
    packed = torch.randint(0, 256, (3, 40, 64), dtype=torch.uint8, generator=g)
    scale = torch.randint(110, 140, (3, 40, 4), dtype=torch.uint8, generator=g)
    fast = er.dequant_mxfp4(packed, scale)
    assert fast.dtype == torch.bfloat16 and fast.shape == (3, 40, 128)
    assert torch.equal(fast.float(), er.dequant_mxfp4_reference(packed, scale))


def test_dequant_matches_sglang_transcription():
    # Transcribed from sglang _dequant_mxfp4_to_bf16_torch (PR for Ergo): fp32 bit-shift scale, lut gather, reshape.
    lut = torch.tensor(er.E2M1)
    packed = torch.randint(0, 256, (8, 16), dtype=torch.uint8)
    scale = torch.randint(100, 150, (8, 1), dtype=torch.uint8)
    lo, hi = (packed & 0x0F).long(), (packed >> 4).long()
    vals = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(8, 32)
    s = (scale.to(torch.int32) << 23).view(torch.float32)
    want = (vals.view(8, 1, 32) * s.unsqueeze(-1)).reshape(8, 32).to(torch.bfloat16)
    assert torch.equal(er.dequant_mxfp4(packed, scale), want)


def test_quantizer_roundtrip_is_close():
    w = torch.randn(4, 64, 128)
    q, s = mxfp4_quantize(w)
    assert _rel(er.dequant_mxfp4_reference(q, s), w) < 0.15


def test_experts_match_transformers(tiny, loaded):
    model, config = loaded
    ours = model.model.layers[1].mlp.experts
    stock = tiny["ref"].model.layers[1].mlp.experts
    x = torch.randn(32, config.hidden_size, dtype=torch.bfloat16)
    idx = torch.stack([torch.randperm(config.num_experts)[: config.num_experts_per_tok] for _ in range(32)])
    w = torch.rand(32, config.num_experts_per_tok)
    with torch.no_grad():
        assert _rel(ours(x, idx, w), stock(x, idx, w)) < 1e-2


def test_logits_match_transformers(tiny, loaded):
    model, _ = loaded
    ids = torch.randint(1000, VOCAB, (2, 40))
    with torch.no_grad():
        got = model(input_ids=ids).logits
        want = tiny["ref"](input_ids=ids).logits
    assert _rel(got, want) < 2e-2
    assert (got.argmax(-1) == want.argmax(-1)).float().mean() > 0.95


def test_name_mapping_matches_transformers_conversion(tiny, tmp_path):
    """The inverse mapping used to write the test checkpoint loads through Transformers' own conversion_mapping."""
    native = dict(tiny["unpacked"])
    for name, t in tiny["ref"].state_dict().items():
        if name.endswith(("experts.up_proj", "experts.down_proj")):
            native[native_name(name)] = t.contiguous()
    save_file(native, str(tmp_path / "model.safetensors"))
    tiny["config"].save_pretrained(tmp_path)
    hf = ErgoForCausalLM.from_pretrained(tmp_path, dtype=torch.bfloat16).eval()
    ref_sd = tiny["ref"].state_dict()
    for name, t in hf.state_dict().items():
        assert torch.equal(t.float(), ref_sd[name].float()), name


def test_bf16_expert_mode_equals_mxfp4(tiny, loaded):
    model, _ = loaded
    bf16, _ = er.load_model(tiny["ckpt"], ["cpu"], experts="bf16", log=lambda *_: None)
    ids = torch.randint(1000, VOCAB, (1, 24))
    with torch.no_grad():
        assert torch.equal(bf16(input_ids=ids).logits, model(input_ids=ids).logits)


def test_layer_truncation(tiny):
    model, config = er.load_model(tiny["ckpt"], ["cpu"], num_layers=3, log=lambda *_: None)
    assert len(model.model.layers) == 3 and config.layer_types == tiny["config"].layer_types[:3]


def test_device_plan_balances_real_sizes(monkeypatch):
    # Approximate published sizes: fp32 embedding and output 8.6 GB each, dense layer 0 ~2 GB, MoE layers ~9.7 GB.
    sizes = {"tok_embeddings.weight": 8.6e9, "output.weight": 8.6e9, "layers.0.feed_forward.up.weight": 2e9}
    sizes |= {f"layers.{i}.feed_forward.up_proj": 9.7e9 for i in range(1, 64)}
    monkeypatch.setattr(er, "tensor_nbytes", lambda _: sizes)
    plan = er.plan_layer_devices(None, 64, ["d0", "d1", "d2", "d3"], "mxfp4")
    assert plan == sorted(plan)
    counts = [plan.count(d) for d in ("d0", "d1", "d2", "d3")]
    assert max(counts) - min(counts) <= 2, counts


def test_chunked_prefill_matches_single_pass(loaded):
    model, config = loaded
    ids = torch.randint(1000, VOCAB, (1, 70))
    single = er.Engine(model, config, prefill_chunk=4096)._forward(ids, DynamicCache(config=config))
    chunked = er.Engine(model, config, prefill_chunk=16)._forward(ids, DynamicCache(config=config))
    assert _rel(chunked, single) < 1e-2


def test_prefix_cache_reuse(loaded):
    model, config = loaded
    engine = er.Engine(model, config, cache_slots=4)
    fresh = lambda ids: engine._forward(torch.tensor([ids]), DynamicCache(config=config))  # noqa: E731
    prompt = torch.randint(1000, VOCAB, (30,)).tolist()
    stats = er.GenStats()
    gen = list(engine.stream(prompt, max_new_tokens=20, temperature=0, stats=stats))
    assert stats.cached_tokens == 0 and len(gen) == 20

    # Next turn: the conversation continues after the full answer -> reuse everything that was fed.
    turn2 = prompt + gen + [5000, 6000, 7000]
    cache, reused = engine._acquire(turn2)
    assert reused == len(prompt) + len(gen) - 1
    assert _rel(engine._forward(torch.tensor([turn2[reused:]]), cache), fresh(turn2)) < 1e-2

    # Regenerate from the same prompt with a different suffix -> roll back to the prompt snapshot (sliding layers
    # have moved past the window during decoding, so the snapshot has to restore them).
    engine.entries.clear()
    list(engine.stream(prompt, max_new_tokens=20, temperature=0))
    retry = prompt + [9000, 9001]
    cache, reused = engine._acquire(retry)
    assert reused == len(prompt)
    assert _rel(engine._forward(torch.tensor([retry[reused:]]), cache), fresh(retry)) < 1e-2

    # Unrelated prompt -> fresh cache.
    assert engine._acquire(torch.randint(1000, VOCAB, (10,)).tolist())[1] == 0


def test_parser_reads_template_output(tok):
    call = {"name": "read_file", "arguments": {"path": "src/app.py"}}
    messages = [
        {"role": "user", "content": "Open the app."},
        {
            "role": "assistant",
            "reasoning_content": "The user wants the file. I will read it.",
            "content": "Reading it now.",
            "tool_calls": [{"type": "function", "function": call}],
        },
    ]
    text = tok.apply_chat_template(messages, tokenize=False)
    after = text.split("Assistant<ctrl0><ctrl1>")[-1]
    ids = tok(after, add_special_tokens=False)["input_ids"]
    parser = er.OutputParser(tok, thinking=True)
    out = {"reasoning": "", "content": "", "tool_call": [], "stop": 0}
    for t in ids:
        for kind, value in parser.feed(t):
            if kind == "tool_call":
                out[kind].append(value)
            elif kind == "stop":
                out["stop"] += 1
                break
            else:
                out[kind] += value
        if out["stop"]:
            break
    assert out["reasoning"].strip() == "The user wants the file. I will read it."
    assert out["content"].strip() == "Reading it now."
    assert [(c["name"], json.loads(c["arguments"])) for c in out["tool_call"]] == [(call["name"], call["arguments"])]
    assert out["stop"] == 1


def test_parser_streams_multibyte_text(tok):
    text = "naïve café — 東京 🚀 done"
    ids = tok(text, add_special_tokens=False)["input_ids"]
    parser = er.OutputParser(tok, thinking=False)
    pieces = [v for t in ids for k, v in parser.feed(t) if k == "content"]
    assert "".join(pieces) == text


class FakeEngine:
    """Replays fixed token ids so server output mapping can be tested without model noise."""

    def __init__(self, ids):
        self.ids = ids

    def stream(self, ids, *, max_new_tokens, stats, **_):
        stats.prompt_tokens = len(ids)
        for t in self.ids[:max_new_tokens]:
            stats.completion_tokens += 1
            yield t
            if t in er.STOP_IDS:
                stats.finish_reason = "stop"
                return


def test_server_tool_calls_and_stream(tok, tmp_path):
    from fastapi.testclient import TestClient

    body = 'Let me check.<ctrl2>Checking.<ctrl3>{"name": "ls", "arguments": {"dir": "."}}<ctrl4><ctrl100>'
    ids = tok(body, add_special_tokens=False)["input_ids"]
    client = TestClient(er.build_app(FakeEngine(ids), tok, "ergo", tmp_path / "req.jsonl"))
    tools = [{"type": "function", "function": {"name": "ls", "description": "list", "parameters": {"type": "object"}}}]
    req = {"model": "ergo", "messages": [{"role": "user", "content": "hi"}], "tools": tools}

    r = client.post("/v1/chat/completions", json=req).json()
    choice = r["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["reasoning_content"].strip() == "Let me check."
    assert choice["message"]["content"].strip() == "Checking."
    assert json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]) == {"dir": "."}

    with client.stream("POST", "/v1/chat/completions", json=req | {"stream": True, "stream_options": {"include_usage": True}}) as s:
        lines = [l.removeprefix("data: ") for l in s.iter_lines() if l.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    chunks = [json.loads(l) for l in lines[:-1]]
    deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"]]
    assert "".join(d.get("content") or "" for d in deltas).strip() == "Checking."
    assert any("tool_calls" in d for d in deltas)
    assert chunks[-1]["usage"]["completion_tokens"] == len(ids)
    assert len((tmp_path / "req.jsonl").read_text().splitlines()) == 2


def test_server_with_tiny_model(loaded, tok, tmp_path):
    from fastapi.testclient import TestClient

    model, config = loaded
    client = TestClient(er.build_app(er.Engine(model, config), tok, "ergo", None))
    assert client.get("/v1/models").json()["data"][0]["id"] == "ergo"
    req = {"model": "ergo", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 6, "temperature": 0}
    r = client.post("/v1/chat/completions", json=req)
    assert r.status_code == 200, r.text
    assert r.json()["usage"]["completion_tokens"] <= 6
    # The next turn re-renders the history, which need not reproduce the sampled tokens exactly; the prompt
    # snapshot still covers the first turn.
    reply = r.json()["choices"][0]["message"]
    turn2 = req["messages"] + [{"role": "assistant", "content": reply["content"] or ""}, {"role": "user", "content": "more"}]
    r2 = client.post("/v1/chat/completions", json=req | {"messages": turn2})
    first_prompt = r.json()["usage"]["prompt_tokens"]
    assert r2.json()["usage"]["prompt_tokens_details"]["cached_tokens"] >= first_prompt

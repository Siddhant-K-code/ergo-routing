"""Run Amazon Ergo (MXFP4 checkpoint) on AMD GPUs.

vLLM and SGLang only support Ergo on NVIDIA. This runtime reuses the Transformers reference modeling code
(`transformers.models.ergo`) and replaces the routed experts with a module that keeps the checkpoint's MXFP4
weights packed and dequantizes only the experts a batch routes to. Layers are placed across the visible GPUs as a
pipeline.

Subcommands:
  selftest  check MXFP4 dequant and one MoE layer against an fp32 reference on the GPU
  chat      interactive sanity chat
  bench     TTFT and batched decode throughput, written to JSON
  serve     OpenAI-compatible /v1/chat/completions with reasoning and tool-call parsing
"""

import argparse
import json
import os
import re
import struct
import sys
import threading
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from transformers import AutoConfig, AutoTokenizer, DynamicCache
from transformers.models.ergo import modeling_ergo as me

STOP_IDS = (1, 248)  # <eos>, <ctrl100>
CTRL1, CTRL2, CTRL3, CTRL4 = 8, 9, 10, 11  # reasoning open/close, tool call open/close

# --------------------------------------------------------------------------------------------------
# MXFP4
# --------------------------------------------------------------------------------------------------

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
_PAIR_LUTS: dict[torch.device, torch.Tensor] = {}


def _pair_lut(device: torch.device) -> torch.Tensor:
    """[256, 2] bf16: the two e2m1 values in one byte, low nibble first."""
    if device not in _PAIR_LUTS:
        e2m1 = torch.tensor(E2M1, dtype=torch.float32)
        b = torch.arange(256)
        _PAIR_LUTS[device] = torch.stack((e2m1[b & 0xF], e2m1[b >> 4]), dim=-1).to(device, torch.bfloat16)
    return _PAIR_LUTS[device]


def dequant_mxfp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """[..., K/2] uint8 + [..., K/32] e8m0 -> [..., K] bf16.

    Same values as SGLang's `_dequant_mxfp4_to_bf16_torch`: an e2m1 value times a power of two is exact in bf16.
    """
    *lead, half_k = packed.shape
    k = half_k * 2
    values = F.embedding(packed.reshape(-1, half_k).to(torch.int32), _pair_lut(packed.device))
    values = values.view(-1, k // 32, 32)
    # e8m0 byte s is 2^(s-127): place it in the bf16 exponent field.
    block_scale = (scale.reshape(-1, k // 32).to(torch.int16) << 7).view(torch.bfloat16).unsqueeze(-1)
    return (values * block_scale).view(*lead, k)


def dequant_mxfp4_reference(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """fp32 reference, written independently of `dequant_mxfp4`."""
    e2m1 = torch.tensor(E2M1, dtype=torch.float32, device=packed.device)
    p = packed.long()
    values = torch.stack((e2m1[p & 0xF], e2m1[p >> 4]), dim=-1).flatten(-2)
    values = values.unflatten(-1, (-1, 32))
    return (values * torch.exp2(scale.float() - 127).unsqueeze(-1)).flatten(-2)


_dequant = dequant_mxfp4


class ErgoRocmExperts(nn.Module):
    """Drop-in for `ErgoExperts` that reads the checkpoint's packed MXFP4 stacks.

    Checkpoint layout: up_proj [E, I, H/2] + up_proj_scale [E, I, H/32]; down_proj [E, H, I/2] + down_proj_scale
    [E, H, I/32]. Each expert is rms_norm(down(relu(up x)^2)) * expert_scale, then the routes are weighted and summed,
    as in Transformers' `ErgoExperts`.
    """

    def __init__(self, config) -> None:
        super().__init__()
        e, h, i = config.num_experts, config.hidden_size, config.moe_intermediate_size
        self.num_experts = e
        self.register_buffer("up_proj", torch.empty(e, i, h // 2, dtype=torch.uint8))
        self.register_buffer("up_proj_scale", torch.empty(e, i, h // 32, dtype=torch.uint8))
        self.register_buffer("down_proj", torch.empty(e, h, i // 2, dtype=torch.uint8))
        self.register_buffer("down_proj_scale", torch.empty(e, h, i // 32, dtype=torch.uint8))
        self.post_expert_norm = me.ErgoExpertNorm(config)
        self.up_bf16: torch.Tensor | None = None
        self.down_bf16: torch.Tensor | None = None

    def materialize_bf16(self) -> None:
        """Dequantize every expert once (about 4x the packed memory) and drop the packed stacks."""
        e = self.num_experts
        up = torch.empty(*self.up_proj.shape[:2], self.up_proj.shape[2] * 2, dtype=torch.bfloat16, device=self.up_proj.device)
        down = torch.empty(
            *self.down_proj.shape[:2], self.down_proj.shape[2] * 2, dtype=torch.bfloat16, device=self.down_proj.device
        )
        for x in range(e):
            up[x] = dequant_mxfp4(self.up_proj[x], self.up_proj_scale[x])
            down[x] = dequant_mxfp4(self.down_proj[x], self.down_proj_scale[x])
        self.up_bf16, self.down_bf16 = up, down
        for name in ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale"):
            self._buffers[name] = torch.empty(0, dtype=torch.uint8, device=up.device)

    def _weights(self, e: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.up_bf16 is not None:
            return self.up_bf16[e], self.down_bf16[e]
        return _dequant(self.up_proj[e], self.up_proj_scale[e]), _dequant(self.down_proj[e], self.down_proj_scale[e])

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor):
        tokens, k = top_k_index.shape
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.num_experts).tolist()
        rows = hidden_states[order // k]
        out = torch.empty_like(rows)
        start = 0
        for e, count in enumerate(counts):
            if count == 0:
                continue
            up, down = self._weights(e)
            h = F.relu(F.linear(rows[start : start + count], up)).square()
            out[start : start + count] = F.linear(h, down)
            start += count
        routed = torch.empty_like(out)
        routed[order] = out
        routed = self.post_expert_norm(routed, flat)
        weighted = routed.view(tokens, k, -1) * top_k_weights.unsqueeze(-1)
        return weighted.sum(1).to(hidden_states.dtype)


def _fp32_linear_fallback() -> None:
    """Some ROCm builds lack mm(out_dtype=float32) for bf16 inputs. Fall back to an fp32 matmul when it fails."""
    original = me.ErgoLinearWithFP32Output.forward

    def forward(self, hidden_states):
        try:
            return original(self, hidden_states)
        except RuntimeError:
            if self.cast_input_to_weight_dtype:
                hidden_states = hidden_states.to(self.weight.dtype)
            return F.linear(hidden_states.float(), self.weight.float())

    me.ErgoLinearWithFP32Output.forward = forward


_fp32_linear_fallback()

# --------------------------------------------------------------------------------------------------
# Checkpoint names -> Transformers names (mirrors the "ergo" entry of transformers' conversion_mapping.py)
# --------------------------------------------------------------------------------------------------

RENAMES = [
    (r"^tok_embeddings\.", "model.embed_tokens."),
    (r"^norm\.", "model.norm."),
    (r"^output\.", "lm_head."),
    (r"^layers\.", "model.layers."),
    (r"\.attention_norm\.", ".input_layernorm."),
    (r"\.post_attention_norm\.", ".post_attention_layernorm."),
    (r"\.ffn_norm\.", ".pre_feedforward_layernorm."),
    (r"\.post_ffn_norm\.", ".post_feedforward_layernorm."),
    (r"\.post_attention_residual\.scale", ".attention_residual_gate.weight"),
    (r"\.post_ffn_residual\.scale", ".feedforward_residual_gate.weight"),
    (r"\.attention\.wqkv\.", ".self_attn.qkv_proj."),
    (r"\.attention\.wo\.", ".self_attn.o_proj."),
    (r"\.attention\.q_norm\.", ".self_attn.q_norm."),
    (r"\.attention\.k_norm\.", ".self_attn.k_norm."),
    (r"\.feed_forward\.up\.", ".mlp.up_proj."),
    (r"\.feed_forward\.down\.", ".mlp.down_proj."),
    (r"\.feed_forward\.gate_kernel$", ".mlp.gate.linear.weight"),
    (r"\.feed_forward\.router_bias$", ".mlp.gate.e_score_correction_bias"),
    (r"\.feed_forward\.up_proj", ".mlp.experts.up_proj"),
    (r"\.feed_forward\.down_proj", ".mlp.experts.down_proj"),
    (r"\.feed_forward\.expert_output_norm\.scale", ".mlp.experts.post_expert_norm.weight"),
    (r"\.feed_forward\.shared_up_proj$", ".mlp.shared_experts.up_proj.weight"),
    (r"\.feed_forward\.shared_down_proj$", ".mlp.shared_experts.down_proj.weight"),
    (r"\.feed_forward\.shared_expert_output_norm\.scale", ".mlp.shared_experts.norm.weight"),
]
# Stored as (in, out) or (hidden, experts) in the checkpoint.
TRANSPOSED = ("feed_forward.gate_kernel", "feed_forward.shared_up_proj", "feed_forward.shared_down_proj")


def to_model_name(name: str) -> tuple[str, bool]:
    out = name
    for pattern, repl in RENAMES:
        out = re.sub(pattern, repl, out)
    return out, name.endswith(TRANSPOSED)


def _layer_of(name: str) -> int | None:
    m = re.match(r"(?:model\.)?layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def read_safetensors_header(path: Path) -> dict:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header


def tensor_nbytes(ckpt: Path) -> dict[str, int]:
    sizes = {}
    for shard in sorted(ckpt.glob("*.safetensors")):
        for name, meta in read_safetensors_header(shard).items():
            sizes[name] = meta["data_offsets"][1] - meta["data_offsets"][0]
    return sizes


def weight_map(ckpt: Path) -> dict[str, str]:
    index = ckpt / "model.safetensors.index.json"
    if index.exists():
        return json.loads(index.read_text())["weight_map"]
    return {name: shard.name for shard in ckpt.glob("*.safetensors") for name in read_safetensors_header(shard)}


def plan_layer_devices(ckpt: Path, num_layers: int, devices: list[str], experts: str) -> list[str]:
    """Contiguous layer ranges per device with roughly equal weight bytes."""
    if len(devices) == 1:
        return devices * num_layers
    per_layer = [0] * num_layers
    edges = 0
    for name, nbytes in tensor_nbytes(ckpt).items():
        layer = _layer_of(name)
        if experts == "bf16" and re.search(r"feed_forward\.(up|down)_proj$", name):
            nbytes *= 4
        elif experts == "bf16" and re.search(r"feed_forward\.(up|down)_proj_scale$", name):
            nbytes = 0
        if layer is None:
            edges += nbytes
        elif layer < num_layers:
            per_layer[layer] += nbytes
    total = sum(per_layer) + edges
    target = total / len(devices)
    acc, plan = edges / 2, []
    for nbytes in per_layer:
        plan.append(devices[min(len(devices) - 1, int((acc + nbytes / 2) / target))])
        acc += nbytes
    return plan


# --------------------------------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------------------------------


def load_config(ckpt: Path, num_layers: int | None = None):
    config = AutoConfig.from_pretrained(ckpt)
    if hasattr(config, "quantization_config"):
        del config.quantization_config  # handled here, not by a Transformers quantizer
    if num_layers:
        config.num_hidden_layers = num_layers
        config.layer_types = config.layer_types[:num_layers]
        config.mlp_layer_types = config.mlp_layer_types[:num_layers]
    config._attn_implementation = "sdpa"
    return config


def _set_tensor(model: nn.Module, name: str, tensor: torch.Tensor) -> None:
    module_name, _, leaf = name.rpartition(".")
    module = model.get_submodule(module_name)
    if leaf in module._buffers:
        module._buffers[leaf] = tensor
    else:
        module._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)


def load_model(
    ckpt: Path,
    devices: list[str],
    *,
    num_layers: int | None = None,
    experts: str = "mxfp4",
    threads: int = 8,
    log=print,
):
    config = load_config(ckpt, num_layers)
    n_layers = config.num_hidden_layers
    with torch.device("meta"):
        model = me.ErgoForCausalLM._from_config(config, dtype=torch.bfloat16)
        for layer in model.model.layers:
            if isinstance(layer.mlp, me.ErgoMoE):
                layer.mlp.experts = ErgoRocmExperts(config)
    model.eval()

    layer_devices = plan_layer_devices(ckpt, n_layers, devices, experts)
    first, last = layer_devices[0], layer_devices[-1]

    def device_for(target: str) -> str:
        layer = _layer_of(target.removeprefix("model."))
        if layer is not None:
            return layer_devices[layer]
        return first if target.startswith("model.embed_tokens") else last

    expected = {n: t for n, t in model.named_parameters()}
    expected |= {n: t for n, t in model.named_buffers() if "rotary_emb" not in n}
    by_shard: dict[str, list[str]] = defaultdict(list)
    for name, shard in weight_map(ckpt).items():
        layer = _layer_of(name)
        if layer is not None and layer >= n_layers:
            continue
        by_shard[shard].append(name)

    from safetensors import safe_open

    loaded: set[str] = set()
    lock = threading.Lock()
    t0 = time.time()
    done_bytes = [0]

    def load_shard(shard: str) -> None:
        with safe_open(ckpt / shard, framework="pt", device="cpu") as f:
            for name in by_shard[shard]:
                target, transpose = to_model_name(name)
                if target not in expected:
                    raise KeyError(f"checkpoint tensor {name} -> {target} has no place in the model")
                ref = expected[target]
                t = f.get_tensor(name).to(device_for(target))
                if transpose:
                    t = t.t()
                if ref.is_floating_point():
                    t = t.to(ref.dtype)
                t = t.contiguous()
                if tuple(t.shape) != tuple(ref.shape):
                    raise ValueError(f"{name}: shape {tuple(t.shape)} != expected {tuple(ref.shape)}")
                _set_tensor(model, target, t)
                with lock:
                    loaded.add(target)
                    done_bytes[0] += t.numel() * t.element_size()
        with lock:
            log(f"  loaded {shard}  {done_bytes[0] / 1e9:7.1f} GB  {time.time() - t0:6.0f}s")

    with ThreadPoolExecutor(max_workers=threads) as pool:
        list(pool.map(load_shard, sorted(by_shard)))

    missing = sorted(set(expected) - loaded)
    if missing:
        raise RuntimeError(f"{len(missing)} tensors missing from checkpoint, e.g. {missing[:5]}")
    model.model.rotary_emb = me.ErgoRotaryEmbedding(config, device=first)

    if experts == "bf16":
        for module in model.modules():
            if isinstance(module, ErgoRocmExperts):
                module.materialize_bf16()
        log(f"  dequantized experts to bf16 in {time.time() - t0:.0f}s")

    if len(set(layer_devices)) > 1:
        from accelerate import dispatch_model

        device_map = {"model.embed_tokens": first, "model.rotary_emb": first, "model.norm": last, "lm_head": last}
        device_map |= {f"model.layers.{i}": d for i, d in enumerate(layer_devices)}
        model = dispatch_model(model, device_map=device_map)
    log(f"loaded {n_layers} layers on {sorted(set(layer_devices))} in {time.time() - t0:.0f}s")
    return model, config


# --------------------------------------------------------------------------------------------------
# Generation engine with conversation prefix reuse
# --------------------------------------------------------------------------------------------------


def snapshot_cache(cache: DynamicCache) -> list:
    """Cheap: cache updates create new tensors, so holding references keeps the old state intact."""
    return [(l.keys, l.values, l.cumulative_length) if l.is_sliding else l.get_seq_length() for l in cache.layers]


def restore_cache(cache: DynamicCache, snap: list) -> None:
    for layer, state in zip(cache.layers, snap):
        if layer.is_sliding:
            layer.keys, layer.values, layer.cumulative_length = state
        else:
            layer.keys = layer.keys[..., :state, :]
            layer.values = layer.values[..., :state, :]


def common_prefix(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


@dataclass
class CacheEntry:
    seq: list[int]  # tokens whose K/V are in `cache`
    cache: DynamicCache
    prompt_len: int
    prompt_snap: list


@dataclass
class GenStats:
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    ttft_s: float = 0.0
    decode_s: float = 0.0
    finish_reason: str = "length"
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        tps = (self.completion_tokens - 1) / self.decode_s if self.decode_s > 0 and self.completion_tokens > 1 else None
        prefill_tps = (self.prompt_tokens - self.cached_tokens) / self.ttft_s if self.ttft_s > 0 else None
        return {
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "ttft_s": round(self.ttft_s, 3),
            "prefill_tok_s": round(prefill_tps, 1) if prefill_tps else None,
            "decode_tok_s": round(tps, 2) if tps else None,
            "finish_reason": self.finish_reason,
        }


def sample(logits: torch.Tensor, temperature: float, top_p: float, generator: torch.Generator | None) -> torch.Tensor:
    if temperature <= 0:
        return logits.argmax(-1)
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    if top_p < 1.0:
        sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
        drop = sorted_probs.cumsum(-1) - sorted_probs > top_p
        sorted_probs = sorted_probs.masked_fill(drop, 0.0)
        choice = torch.multinomial(sorted_probs / sorted_probs.sum(-1, keepdim=True), 1, generator=generator)
        return sorted_idx.gather(-1, choice).squeeze(-1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


class Engine:
    def __init__(self, model, config, *, prefill_chunk: int = 4096, cache_slots: int = 4):
        self.model = model
        self.config = config
        self.prefill_chunk = prefill_chunk
        self.cache_slots = cache_slots
        self.entries: list[CacheEntry] = []
        self.device = model.model.embed_tokens.weight.device
        self.lock = threading.Lock()

    @torch.inference_mode()
    def _forward(self, ids: torch.Tensor, cache: DynamicCache) -> torch.Tensor:
        logits = None
        for start in range(0, ids.shape[1], self.prefill_chunk):
            chunk = ids[:, start : start + self.prefill_chunk].to(self.device)
            out = self.model(input_ids=chunk, cache=cache, use_cache=True, logits_to_keep=1)
            logits = out.logits[:, -1]
        return logits.float()

    def _acquire(self, ids: list[int]) -> tuple[DynamicCache, int]:
        best = (0, None, False)
        for entry in self.entries:
            n = common_prefix(entry.seq, ids)
            if n == len(entry.seq) and len(ids) > n:
                cand = (n, entry, False)
            elif n >= entry.prompt_len and len(ids) > entry.prompt_len:
                cand = (entry.prompt_len, entry, True)
            else:
                continue
            if cand[0] > best[0]:
                best = cand
        reused, entry, rollback = best
        if entry is None:
            return DynamicCache(config=self.config), 0
        self.entries.remove(entry)
        if rollback:
            restore_cache(entry.cache, entry.prompt_snap)
        return entry.cache, reused

    def stream(
        self,
        ids: list[int],
        *,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_p: float = 0.99,
        seed: int | None = None,
        stats: GenStats | None = None,
    ):
        """Yield generated token ids for one prompt. Reuses a cached conversation prefix when one matches."""
        stats = stats or GenStats()
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        with self.lock:
            t0 = time.perf_counter()
            cache, reused = self._acquire(ids)
            stats.prompt_tokens, stats.cached_tokens = len(ids), reused
            logits = self._forward(torch.tensor([ids[reused:]]), cache)
            snap = snapshot_cache(cache)
            generated: list[int] = []
            t_first = None
            consistent = True  # False if a forward pass was interrupted part way
            try:
                for _ in range(max_new_tokens):
                    token = int(sample(logits, temperature, top_p, generator)[0])
                    generated.append(token)
                    if t_first is None:
                        t_first = time.perf_counter()
                        stats.ttft_s = t_first - t0
                    yield token
                    if token in STOP_IDS:
                        stats.finish_reason = "stop"
                        break
                    if len(generated) == max_new_tokens:
                        break
                    consistent = False
                    logits = self._forward(torch.tensor([[token]]), cache)
                    consistent = True
            finally:
                stats.completion_tokens = len(generated)
                stats.decode_s = time.perf_counter() - t_first if t_first else 0.0
                if consistent:
                    # The last sampled token is never fed, so its K/V are not in the cache.
                    self.entries.insert(0, CacheEntry(ids + generated[:-1], cache, len(ids), snap))
                    del self.entries[self.cache_slots :]

    @torch.inference_mode()
    def batch_decode(self, prompts: torch.Tensor, new_tokens: int) -> dict:
        """Equal-length prompts, fresh cache, greedy, no early stop. For throughput measurement."""
        with self.lock:
            cache = DynamicCache(config=self.config)
            sync = lambda: [torch.cuda.synchronize(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else None  # noqa: E731
            t0 = time.perf_counter()
            logits = self._forward(prompts, cache)
            token = logits.argmax(-1)
            sync()
            t1 = time.perf_counter()
            for _ in range(new_tokens - 1):
                logits = self._forward(token[:, None], cache)
                token = logits.argmax(-1)
            sync()
            t2 = time.perf_counter()
        b = prompts.shape[0]
        decode_s = t2 - t1
        return {
            "batch": b,
            "prompt_tokens": prompts.shape[1],
            "new_tokens": new_tokens,
            "prefill_s": round(t1 - t0, 3),
            "decode_s": round(decode_s, 3),
            "per_seq_tok_s": round((new_tokens - 1) / decode_s, 3),
            "total_tok_s": round(b * (new_tokens - 1) / decode_s, 3),
        }


# --------------------------------------------------------------------------------------------------
# Output parsing (Ergo chat format: <ctrl1>reasoning<ctrl2>content<ctrl3>{tool json}<ctrl4>...<ctrl100>)
# --------------------------------------------------------------------------------------------------


class OutputParser:
    """Turns generated token ids into reasoning, content and tool-call events."""

    def __init__(self, tokenizer, *, thinking: bool = True):
        self.tok = tokenizer
        self.state = "reasoning" if thinking else "content"
        self._reset_segment(CTRL1 if thinking else CTRL2)
        self.tool_ids: list[int] = []
        self.calls = 0

    def _reset_segment(self, opener: int) -> None:
        # Seed the segment with its opening control token so the first real token keeps its leading space.
        self.seg = [opener]
        self.prefix_off, self.read_off = 0, 1

    def _delta(self) -> str:
        prefix = self.tok.decode(self.seg[self.prefix_off : self.read_off], skip_special_tokens=False)
        text = self.tok.decode(self.seg[self.prefix_off :], skip_special_tokens=False)
        if len(text) > len(prefix) and not text.endswith("\ufffd"):
            self.prefix_off, self.read_off = self.read_off, len(self.seg)
            return text[len(prefix) :]
        return ""

    def feed(self, token: int) -> list[tuple[str, object]]:
        if token in STOP_IDS:
            return [("stop", None)]
        if self.state == "tool":
            if token == CTRL4:
                raw = self.tok.decode(self.tool_ids, skip_special_tokens=False)
                self.tool_ids = []
                self.state = "content"
                self._reset_segment(CTRL4)
                try:
                    call = json.loads(raw)
                    name, args = call["name"], call.get("arguments", {})
                except (ValueError, KeyError, TypeError):
                    return [("content", f"<ctrl3>{raw}<ctrl4>")]
                self.calls += 1
                return [("tool_call", {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)})]
            self.tool_ids.append(token)
            return []
        if token == CTRL2 and self.state == "reasoning":
            self.state = "content"
            self._reset_segment(CTRL2)
            return []
        if token == CTRL3:
            self.state = "tool"
            return []
        if token in (CTRL1, CTRL2, CTRL4):
            return []
        self.seg.append(token)
        delta = self._delta()
        return [(self.state, delta)] if delta else []


# --------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------


def _devices(n: int | None) -> list[str]:
    if not torch.cuda.is_available():
        return ["cpu"]
    count = torch.cuda.device_count()
    return [f"cuda:{i}" for i in range(n or count)]


def _common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--ckpt", type=Path, default=Path(os.environ.get("ERGO_CKPT", "/data/ergo")))
    p.add_argument("--gpus", type=int, default=None, help="number of visible GPUs to use (default: all)")
    p.add_argument("--layers", type=int, default=None, help="load only the first N layers (smoke tests)")
    p.add_argument("--experts", choices=["mxfp4", "bf16"], default="mxfp4", help="bf16 needs ~2.3 TB of GPU memory")
    p.add_argument("--compile-dequant", action="store_true", help="torch.compile the MXFP4 dequant")
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--tokenizer", default=None, help="tokenizer path or repo (default: --ckpt)")


def _load(args):
    global _dequant
    if args.compile_dequant:
        _dequant = torch.compile(dequant_mxfp4, dynamic=False)
    model, config = load_model(args.ckpt, _devices(args.gpus), num_layers=args.layers, experts=args.experts, threads=args.threads)
    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.ckpt)
    return Engine(model, config, prefill_chunk=args.prefill_chunk), tok


def _gpu_info() -> dict:
    if not torch.cuda.is_available():
        return {"device": "cpu"}
    props = torch.cuda.get_device_properties(0)
    return {
        "device": props.name,
        "gcn_arch": getattr(props, "gcnArchName", None),
        "gpus": torch.cuda.device_count(),
        "memory_gib_each": round(props.total_memory / 2**30, 1),
        "torch": torch.__version__,
        "hip": torch.version.hip,
    }


def cmd_selftest(args) -> int:
    """Check dequant and one MoE layer against an fp32 reference using real weights. Needs --layers >= 2."""
    args.layers = max(args.layers or 2, 2)
    engine, tok = _load(args)
    experts = engine.model.model.layers[1].mlp.experts
    dev = experts.up_proj.device
    ok = True
    for e in (0, 17, 255 % experts.num_experts):
        a = dequant_mxfp4(experts.up_proj[e], experts.up_proj_scale[e]).float()
        b = dequant_mxfp4_reference(experts.up_proj[e], experts.up_proj_scale[e])
        exact = torch.equal(a, b)
        ok &= exact
        print(f"dequant expert {e}: exact={exact} absmax={b.abs().max().item():.4g}")

    torch.manual_seed(0)
    x = torch.randn(16, engine.config.hidden_size, device=dev, dtype=torch.bfloat16)
    idx = torch.randint(0, experts.num_experts, (16, engine.config.num_experts_per_tok), device=dev)
    w = torch.rand(16, engine.config.num_experts_per_tok, device=dev)
    with torch.inference_mode():
        got = experts(x, idx, w).float()
        ref = torch.zeros_like(got)
        for t in range(16):
            for j in range(idx.shape[1]):
                e = int(idx[t, j])
                up = dequant_mxfp4_reference(experts.up_proj[e], experts.up_proj_scale[e])
                down = dequant_mxfp4_reference(experts.down_proj[e], experts.down_proj_scale[e])
                y = (F.relu(x[t].float() @ up.T) ** 2) @ down.T
                y = F.rms_norm(y, (y.shape[-1],), eps=engine.config.rms_norm_eps) * experts.post_expert_norm.weight[e]
                ref[t] += w[t, j] * y
    rel = ((got - ref).norm() / ref.norm()).item()
    print(f"MoE layer 1 vs fp32 reference: rel_err={rel:.4f} (bf16 compute, expect < 0.02)")
    ok &= rel < 0.02

    ids = tok("The capital of France is", add_special_tokens=False)["input_ids"]
    t0 = time.perf_counter()
    with torch.inference_mode():
        logits = engine._forward(torch.tensor([ids]), DynamicCache(config=engine.config))
    print(f"truncated forward ({engine.config.num_hidden_layers} layers): finite={bool(torch.isfinite(logits).all())} {time.perf_counter() - t0:.2f}s")
    ok &= bool(torch.isfinite(logits).all())
    print(json.dumps(_gpu_info()))
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def cmd_chat(args) -> int:
    engine, tok = _load(args)
    messages = []
    while True:
        try:
            user = input("\nuser> ").strip()
        except EOFError:
            return 0
        if not user:
            continue
        messages.append({"role": "user", "content": user})
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=args.think)
        ids = tok(prompt, add_special_tokens=False)["input_ids"]
        parser, stats, answer, reasoning = OutputParser(tok, thinking=args.think), GenStats(), [], []
        for token in engine.stream(ids, max_new_tokens=args.max_tokens, temperature=args.temperature, stats=stats):
            for kind, value in parser.feed(token):
                if kind in ("reasoning", "content"):
                    (reasoning if kind == "reasoning" else answer).append(value)
                    print(f"\033[2m{value}\033[0m" if kind == "reasoning" else value, end="", flush=True)
        print(f"\n[{json.dumps(stats.as_dict())}]")
        messages.append({"role": "assistant", "content": "".join(answer), "reasoning_content": "".join(reasoning)})


def cmd_bench(args) -> int:
    engine, _ = _load(args)
    g = torch.Generator().manual_seed(0)
    result = {"gpu": _gpu_info(), "experts": args.experts, "compile_dequant": args.compile_dequant, "ttft": [], "decode": []}
    usd_per_hour = args.usd_per_hour

    for n in args.prompt_lens:
        ids = torch.randint(1000, 200000, (1, n), generator=g)
        r = engine.batch_decode(ids, 2)
        r = {"prompt_tokens": n, "prefill_s": r["prefill_s"], "prefill_tok_s": round(n / r["prefill_s"], 1)}
        print("ttft", r, flush=True)
        result["ttft"].append(r)
    for b in args.batches:
        ids = torch.randint(1000, 200000, (b, args.decode_prompt_len), generator=g)
        r = engine.batch_decode(ids, args.new_tokens)
        if usd_per_hour:
            r["usd_per_m_output_tokens"] = round(usd_per_hour / 3600 / r["total_tok_s"] * 1e6, 2)
        print("decode", r, flush=True)
        result["decode"].append(r)
    result["usd_per_hour"] = usd_per_hour
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


def build_app(engine: Engine, tok, served_name: str, log_path: Path | None):
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, StreamingResponse

    app = FastAPI()

    def log_request(entry: dict) -> None:
        if log_path:
            with open(log_path, "a") as f:
                f.write(json.dumps(entry) + "\n")

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": served_name, "object": "model", "owned_by": "local"}]}

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        kwargs = dict(body.get("chat_template_kwargs") or {})
        thinking = kwargs.get("enable_thinking", body.get("reasoning_effort") not in ("none", "minimal"))
        messages = body["messages"]
        for m in messages:
            if m.get("role") == "assistant" and m.get("reasoning_content") is None and m.get("reasoning") is not None:
                m["reasoning_content"] = m["reasoning"]
        try:
            prompt = tok.apply_chat_template(
                messages,
                tools=body.get("tools") or None,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=thinking,
            )
        except Exception as exc:  # template errors are client errors
            return JSONResponse({"error": {"message": str(exc), "type": "invalid_request_error"}}, status_code=400)
        ids = tok(prompt, add_special_tokens=False)["input_ids"]
        max_new = body.get("max_completion_tokens") or body.get("max_tokens") or 8192
        temperature = body.get("temperature", 1.0)
        top_p = body.get("top_p", 0.99)
        seed = body.get("seed")
        rid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        def events():
            parser, stats = OutputParser(tok, thinking=thinking), GenStats()
            for token in engine.stream(ids, max_new_tokens=max_new, temperature=temperature, top_p=top_p, seed=seed, stats=stats):
                for kind, value in parser.feed(token):
                    yield kind, value, stats
            finish = "tool_calls" if parser.calls else stats.finish_reason
            yield "finish", finish, stats

        def usage(stats: GenStats) -> dict:
            return {
                "prompt_tokens": stats.prompt_tokens,
                "completion_tokens": stats.completion_tokens,
                "total_tokens": stats.prompt_tokens + stats.completion_tokens,
                "prompt_tokens_details": {"cached_tokens": stats.cached_tokens},
            }

        def chunk(delta: dict, finish=None) -> str:
            payload = {
                "id": rid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": served_name,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            return f"data: {json.dumps(payload)}\n\n"

        if body.get("stream"):

            def sse():
                yield chunk({"role": "assistant", "content": ""})
                n_calls = 0
                for kind, value, stats in events():
                    if kind == "reasoning":
                        yield chunk({"reasoning_content": value})
                    elif kind == "content":
                        yield chunk({"content": value})
                    elif kind == "tool_call":
                        call = {"index": n_calls, "id": f"call_{uuid.uuid4().hex[:24]}", "type": "function", "function": value}
                        n_calls += 1
                        yield chunk({"tool_calls": [call]})
                    elif kind == "finish":
                        yield chunk({}, value)
                        if (body.get("stream_options") or {}).get("include_usage"):
                            payload = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": served_name, "choices": [], "usage": usage(stats)}
                            yield f"data: {json.dumps(payload)}\n\n"
                        log_request({"id": rid, "time": created, "tools": len(body.get("tools") or []), **stats.as_dict(), "finish": value})
                yield "data: [DONE]\n\n"

            return StreamingResponse(sse(), media_type="text/event-stream")

        def run() -> dict:
            content, reasoning, calls, finish, stats = [], [], [], "stop", None
            for kind, value, stats in events():
                if kind == "reasoning":
                    reasoning.append(value)
                elif kind == "content":
                    content.append(value)
                elif kind == "tool_call":
                    calls.append({"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function", "function": value})
                elif kind == "finish":
                    finish = value
            message = {"role": "assistant", "content": "".join(content) or None, "reasoning_content": "".join(reasoning) or None}
            if calls:
                message["tool_calls"] = calls
            log_request({"id": rid, "time": created, "tools": len(body.get("tools") or []), **stats.as_dict(), "finish": finish})
            return {
                "id": rid,
                "object": "chat.completion",
                "created": created,
                "model": served_name,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": usage(stats),
            }

        from starlette.concurrency import run_in_threadpool

        return JSONResponse(await run_in_threadpool(run))

    return app


def cmd_serve(args) -> int:
    import uvicorn

    engine, tok = _load(args)
    engine.cache_slots = args.cache_slots
    app = build_app(engine, tok, args.served_model_name, args.request_log)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("selftest")
    _common_args(p)
    p.set_defaults(fn=cmd_selftest)

    p = sub.add_parser("chat")
    _common_args(p)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--no-think", dest="think", action="store_false")
    p.set_defaults(fn=cmd_chat)

    p = sub.add_parser("bench")
    _common_args(p)
    p.add_argument("--prompt-lens", type=int, nargs="+", default=[1024, 8192, 32768])
    p.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    p.add_argument("--decode-prompt-len", type=int, default=512)
    p.add_argument("--new-tokens", type=int, default=128)
    p.add_argument("--usd-per-hour", type=float, default=None)
    p.add_argument("--out", type=Path, default=Path("results/bench.json"))
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("serve")
    _common_args(p)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--served-model-name", default="ergo")
    p.add_argument("--cache-slots", type=int, default=4)
    p.add_argument("--request-log", type=Path, default=Path("results/requests.jsonl"))
    p.set_defaults(fn=cmd_serve)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())

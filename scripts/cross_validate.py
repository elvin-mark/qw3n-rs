#!/usr/bin/env python3
"""
Create small dummy versions of the entire Qwen family:
  1. Qwen2.5 (Dense, QKV biases, no QK-norm)
  2. Qwen3 (Dense, QK-norm)
  3. Qwen3-MoE (QK-norm + TopK MoE)
  4. Qwen3.5-35B-A3B (Hybrid 3:1 Gated DeltaNet + Gated Full Attn + MoE + Gated Shared Expert)
  5. Qwen4-35B-A3B (4-stream Hyper-Connections + Gated DeltaNet + QSA Indexer + MoE + Shared Expert + PLE N-Gram Embedding)
and cross-validate our pure-Rust `qw3n` engine (both CPU and Vulkan GPU) against official
HuggingFace `transformers` PyTorch across prefill and multi-step KV/state-cached decode!
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import (
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
    Qwen3_5MoeForCausalLM,
    Qwen3_5MoeTextConfig,
    Qwen4ExpForCausalLM,
    Qwen4ExpTextConfig,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DUMMY_ROOT = REPO_ROOT / "dummy_models"
RUST_BIN = REPO_ROOT / "target" / "release" / "qw3n"

VOCAB_SIZE = 256
EOS_ID = 2
PAD_ID = 0


def write_dummy_tokenizer(model_dir: Path) -> None:
    vocab = {"<pad>": PAD_ID, "<bos>": 1, "<|im_end|>": EOS_ID, "<|im_start|>": 3}
    for i in range(4, VOCAB_SIZE):
        vocab[f"t{i}"] = i
    tok = {
        "version": "1.0",
        "added_tokens": [
            {"id": PAD_ID, "content": "<pad>", "special": True},
            {"id": 1, "content": "<bos>", "special": True},
            {"id": EOS_ID, "content": "<|im_end|>", "special": True},
            {"id": 3, "content": "<|im_start|>", "special": True},
        ],
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }
    (model_dir / "tokenizer.json").write_text(json.dumps(tok, indent=2))


def randomize_params(model: torch.nn.Module, seed: int) -> None:
    """Populate all parameters with realistic deterministic non-trivial values."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "A_log" in name:
                param.copy_(torch.empty(param.shape).uniform_(-2.0, 0.5, generator=g))
            elif "dt_bias" in name:
                param.copy_(0.5 + 0.2 * torch.randn(param.shape, generator=g))
            elif "norm" in name and "weight" in name:
                # Keep zero-centered norms near 0 and 1-centered norms near 1
                mean = float(param.mean().item())
                base = 1.0 if abs(mean - 1.0) < 0.2 else 0.0
                param.copy_(base + 0.1 * torch.randn(param.shape, generator=g))
            elif "conv1d" in name:
                param.copy_(0.1 * torch.randn(param.shape, generator=g))
            elif "bias" in name:
                param.copy_(0.05 * torch.randn(param.shape, generator=g))
            else:
                param.copy_(0.06 * torch.randn(param.shape, generator=g))


def run_hf_reference(model: torch.nn.Module, prompt_ids: list[int], decode_steps: int) -> np.ndarray:
    """Run HF PyTorch prefill + greedy autoregressive cached decode, returning [1 + decode_steps, vocab]."""
    model.eval()
    all_logits = []
    with torch.no_grad():
        inp = torch.tensor([prompt_ids], dtype=torch.long)
        out = model(input_ids=inp, use_cache=True)
        last = out.logits[0, -1].float().cpu().numpy()
        all_logits.append(last)
        past = out.past_key_values
        next_tok = int(np.argmax(last))

        for _ in range(decode_steps):
            step_inp = torch.tensor([[next_tok]], dtype=torch.long)
            out = model(input_ids=step_inp, past_key_values=past, use_cache=True)
            last = out.logits[0, -1].float().cpu().numpy()
            all_logits.append(last)
            past = out.past_key_values
            next_tok = int(np.argmax(last))

    return np.stack(all_logits, axis=0)


def run_rust(model_dir: Path, prompt_ids: list[int], decode_steps: int, device: str, kv_type: str = "f32") -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        out_path = Path(tf.name)
    try:
        cmd = [
            str(RUST_BIN),
            "dump-logits",
            "--model", str(model_dir),
            "--tokens", ",".join(str(x) for x in prompt_ids),
            "--out", str(out_path),
            "--device", device,
            "--kv-type", kv_type,
            "--decode-steps", str(decode_steps),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"qw3n failed ({device}): {res.stderr}")
        arr = np.fromfile(out_path, dtype=np.float32)
        return arr.reshape(1 + decode_steps, VOCAB_SIZE)
    finally:
        out_path.unlink(missing_ok=True)


def compare(label: str, hf: np.ndarray, rs: np.ndarray, tol: float = 5e-3) -> None:
    assert hf.shape == rs.shape, f"{label}: shape mismatch {hf.shape} vs {rs.shape}"
    max_diff = float(np.max(np.abs(hf - rs)))
    hf_flat = hf.reshape(-1).astype(np.float64)
    rs_flat = rs.reshape(-1).astype(np.float64)
    cos = float(np.dot(hf_flat, rs_flat) / (np.linalg.norm(hf_flat) * np.linalg.norm(rs_flat) + 1e-12))
    hf_toks = [int(np.argmax(row)) for row in hf]
    rs_toks = [int(np.argmax(row)) for row in rs]
    ok = (max_diff <= tol or cos >= 0.9999) and hf_toks == rs_toks
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {label:36s} max_diff={max_diff:.2e} cos={cos:.6f} argmax_match={hf_toks == rs_toks} ({rs_toks})")
    if not ok:
        raise AssertionError(f"{label} failed parity check: max_diff={max_diff}, cos={cos}, hf={hf_toks}, rs={rs_toks}")


def validate_model(name: str, model: torch.nn.Module, seed: int, devices: list[str], prompt_ids: list[int], decode_steps: int = 3) -> None:
    print(f"\n=== {name} ===")
    randomize_params(model, seed)
    model_dir = DUMMY_ROOT / name
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(model_dir, safe_serialization=True)
    write_dummy_tokenizer(model_dir)

    hf_logits = run_hf_reference(model, prompt_ids, decode_steps)
    for dev in devices:
        kv_type = "f16" if dev == "vulkan" else "f32"
        tol = 2e-2 if kv_type == "f16" else 5e-3
        rs_logits = run_rust(model_dir, prompt_ids, decode_steps, dev, kv_type=kv_type)
        compare(f"{name} [{dev}/{kv_type}]", hf_logits, rs_logits, tol=tol)


def main() -> None:
    if not RUST_BIN.exists():
        print(f"Release binary not found at {RUST_BIN}; build with `cargo build --release` first.", file=sys.stderr)
        sys.exit(1)

    DUMMY_ROOT.mkdir(parents=True, exist_ok=True)

    # Detect if Vulkan GPU is available
    devices = ["cpu"]
    probe = subprocess.run([str(RUST_BIN), "--help"], capture_output=True)
    assert probe.returncode == 0
    # Quick vulkan probe via vulkaninfo
    if subprocess.run(["which", "vulkaninfo"], capture_output=True).returncode == 0:
        devices.append("vulkan")

    prompt = [5, 17, 42, 99, 12, 73, 8]

    # 1. Qwen2.5 Dense (QKV biases, standard RMSNorm, no QK-norm)
    cfg_q2 = Qwen2Config(
        vocab_size=VOCAB_SIZE,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        tie_word_embeddings=True,
        eos_token_id=EOS_ID,
        pad_token_id=PAD_ID,
    )
    validate_model("dummy_qwen2_5", Qwen2ForCausalLM(cfg_q2), seed=101, devices=devices, prompt_ids=prompt)

    # 2. Qwen3 Dense (QK-norm, standard RMSNorm)
    cfg_q3 = Qwen3Config(
        vocab_size=VOCAB_SIZE,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        tie_word_embeddings=False,
        eos_token_id=EOS_ID,
        pad_token_id=PAD_ID,
    )
    validate_model("dummy_qwen3", Qwen3ForCausalLM(cfg_q3), seed=202, devices=devices, prompt_ids=prompt)

    # 3. Qwen3-MoE (QK-norm + TopK MoE)
    cfg_q3m = Qwen3MoeConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=8,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        decoder_sparse_step=1,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        tie_word_embeddings=False,
        eos_token_id=EOS_ID,
        pad_token_id=PAD_ID,
    )
    validate_model("dummy_qwen3_moe", Qwen3MoeForCausalLM(cfg_q3m), seed=303, devices=devices, prompt_ids=prompt)

    # 4. Qwen3.5-35B-A3B (Hybrid 3:1 Gated DeltaNet + Gated Full Attention + Partial RoPE + MoE + Shared Expert)
    cfg_q35 = Qwen3_5MoeTextConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=48,
        shared_expert_intermediate_size=48,
        num_experts=8,
        num_experts_per_tok=2,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
        tie_word_embeddings=False,
        eos_token_id=EOS_ID,
        pad_token_id=PAD_ID,
    )
    validate_model("dummy_qwen3_5_35b_a3b", Qwen3_5MoeForCausalLM(cfg_q35), seed=404, devices=devices, prompt_ids=prompt)

    # 5. Qwen4-35B-A3B (4-stream Hyper-Connections + Gated DeltaNet + QSA Indexer + MoE + Shared Expert + PLE)
    cfg_q4 = Qwen4ExpTextConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=48,
        shared_expert_intermediate_size=48,
        num_experts=8,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        hc_count=4,
        hc_lowrank=32,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=4,
        indexer_compress_ratio=2,
        ple_layer_ids=[1],
        ple_embed_dim=32,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=100,
        make_ngram_vocab_size_divisible_by=16,
        seed=1234,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
        tie_word_embeddings=False,
        eos_token_id=EOS_ID,
        pad_token_id=PAD_ID,
    )
    validate_model("dummy_qwen4_35b_a3b", Qwen4ExpForCausalLM(cfg_q4), seed=505, devices=devices, prompt_ids=prompt)

    print("\nALL QWEN FAMILY CROSS-VALIDATIONS PASSED (Qwen2.5 -> Qwen3 -> Qwen3-MoE -> Qwen3.5-35B-A3B -> Qwen4-35B-A3B)!")


if __name__ == "__main__":
    main()

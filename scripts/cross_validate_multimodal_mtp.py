#!/usr/bin/env python3
"""
Cross-validate:
  1. Multimodal Vision + 3D mRoPE for Qwen3.5-35B-A3B (`Qwen3_5MoeForConditionalGeneration`)
     and Qwen4-35B-A3B (`Qwen4ExpForConditionalGeneration`) against official HuggingFace
     `transformers` PyTorch across prefill + 3 cached autoregressive decode steps (CPU & Vulkan).
  2. Lossless MTP Speculative Decoding (`--mtp 3`) on both standard attention (Qwen3) and
     hybrid recurrent Gated DeltaNet (Qwen3.5-35B-A3B), proving bit-identical output vs
     standard greedy decoding!
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import (
    Qwen3Config,
    Qwen3ForCausalLM,
    Qwen3_5MoeConfig,
    Qwen3_5MoeForCausalLM,
    Qwen3_5MoeForConditionalGeneration,
    Qwen3_5MoeTextConfig,
    Qwen3_5MoeVisionConfig,
    Qwen4ExpConfig,
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpTextConfig,
    Qwen4ExpVisionConfig,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DUMMY_ROOT = REPO_ROOT / "dummy_models"
RUST_BIN = REPO_ROOT / "target" / "release" / "qw3n"

VOCAB_SIZE = 256
PAD_ID = 0
EOS_ID = 2
VISION_START_ID = 240
VISION_END_ID = 241
IMAGE_TOKEN_ID = 242
VIDEO_TOKEN_ID = 243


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
            {"id": VISION_START_ID, "content": "<|vision_start|>", "special": True},
            {"id": VISION_END_ID, "content": "<|vision_end|>", "special": True},
            {"id": IMAGE_TOKEN_ID, "content": "<|image_pad|>", "special": True},
        ],
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }
    (model_dir / "tokenizer.json").write_text(json.dumps(tok, indent=2))


def randomize_params(model: torch.nn.Module, seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "A_log" in name:
                param.copy_(torch.empty(param.shape).uniform_(-2.0, 0.5, generator=g))
            elif "dt_bias" in name:
                param.copy_(0.5 + 0.2 * torch.randn(param.shape, generator=g))
            elif "norm" in name and "weight" in name:
                mean = float(param.mean().item())
                base = 1.0 if abs(mean - 1.0) < 0.2 else 0.0
                param.copy_(base + 0.1 * torch.randn(param.shape, generator=g))
            elif "conv1d" in name:
                param.copy_(0.1 * torch.randn(param.shape, generator=g))
            elif "bias" in name:
                param.copy_(0.05 * torch.randn(param.shape, generator=g))
            else:
                param.copy_(0.06 * torch.randn(param.shape, generator=g))


def run_hf_multimodal(
    model: torch.nn.Module,
    input_ids: list[int],
    pixel_values: torch.Tensor,
    grid_thw: torch.Tensor,
    decode_steps: int,
) -> np.ndarray:
    model.eval()
    all_logits = []
    mm_types = torch.tensor(
        [[1 if tid == IMAGE_TOKEN_ID else 0 for tid in input_ids]], dtype=torch.int32
    )
    with torch.no_grad():
        inp = torch.tensor([input_ids], dtype=torch.long)
        out = model(
            input_ids=inp,
            pixel_values=pixel_values,
            image_grid_thw=grid_thw,
            mm_token_type_ids=mm_types,
            use_cache=True,
        )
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


def run_rust_multimodal(
    model_dir: Path,
    input_ids: list[int],
    pixel_values: np.ndarray,
    grid_thw: list[int],
    decode_steps: int,
    device: str,
    kv_type: str,
) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf_out, tempfile.NamedTemporaryFile(
        suffix=".bin", delete=False
    ) as tf_pix:
        out_path = Path(tf_out.name)
        pix_path = Path(tf_pix.name)
    try:
        pixel_values.astype(np.float32).tofile(pix_path)
        cmd = [
            str(RUST_BIN),
            "dump-logits",
            "--model", str(model_dir),
            "--tokens", ",".join(str(x) for x in input_ids),
            "--pixels-bin", str(pix_path),
            "--grid-thw", ",".join(str(x) for x in grid_thw),
            "--out", str(out_path),
            "--device", device,
            "--kv-type", kv_type,
            "--decode-steps", str(decode_steps),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"qw3n multimodal failed ({device}): {res.stderr}")
        arr = np.fromfile(out_path, dtype=np.float32)
        return arr.reshape(1 + decode_steps, VOCAB_SIZE)
    finally:
        out_path.unlink(missing_ok=True)
        pix_path.unlink(missing_ok=True)


def compare(label: str, hf: np.ndarray, rs: np.ndarray, tol: float = 5e-3) -> None:
    max_diff = float(np.max(np.abs(hf - rs)))
    hf_flat = hf.reshape(-1).astype(np.float64)
    rs_flat = rs.reshape(-1).astype(np.float64)
    cos = float(np.dot(hf_flat, rs_flat) / (np.linalg.norm(hf_flat) * np.linalg.norm(rs_flat) + 1e-12))
    hf_toks = [int(np.argmax(row)) for row in hf]
    rs_toks = [int(np.argmax(row)) for row in rs]
    ok = (max_diff <= tol or cos >= 0.9999) and hf_toks == rs_toks
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {label:42s} max_diff={max_diff:.2e} cos={cos:.6f} argmax_match={hf_toks == rs_toks} ({rs_toks})")
    if not ok:
        raise AssertionError(f"{label} failed: max_diff={max_diff}, cos={cos}, hf={hf_toks}, rs={rs_toks}")


def test_multimodal(devices: list[str]) -> None:
    # Small image grid: T=1, H=4, W=4 -> 16 patches, spatial_merge_size=2 -> 4 merged visual tokens
    grid = [1, 4, 4]
    patch_size = 4
    temporal_patch = 2
    in_ch = 3
    patch_dim = in_ch * temporal_patch * patch_size * patch_size
    g = torch.Generator().manual_seed(777)
    pixels = torch.randn(16, patch_dim, generator=g, dtype=torch.float32)
    grid_thw = torch.tensor([grid], dtype=torch.long)
    # Prompt: [text, vision_start, 4x image_token, vision_end, text, text]
    prompt_ids = [5, 17, VISION_START_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, VISION_END_ID, 42, 99]

    # 1. Qwen3.5-35B-A3B Multimodal (Vision ViT + 3D mRoPE + Gated DeltaNet + MoE + Shared Expert)
    print("\n=== dummy_qwen3_5_35b_a3b_vl (Multimodal Vision + 3D mRoPE) ===")
    vcfg35 = Qwen3_5MoeVisionConfig(
        depth=2,
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        in_channels=in_ch,
        patch_size=patch_size,
        spatial_merge_size=2,
        temporal_patch_size=temporal_patch,
        out_hidden_size=64,
        num_position_embeddings=16,
        rope_parameters={"rope_type": "axial", "rope_theta": 10000.0},
    )
    tcfg35 = Qwen3_5MoeTextConfig(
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
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1],
        },
        tie_word_embeddings=False,
        eos_token_id=EOS_ID,
        pad_token_id=PAD_ID,
    )
    cfg35 = Qwen3_5MoeConfig(
        text_config=tcfg35,
        vision_config=vcfg35,
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
        vision_start_token_id=VISION_START_ID,
        vision_end_token_id=VISION_END_ID,
        tie_word_embeddings=False,
    )
    model35 = Qwen3_5MoeForConditionalGeneration(cfg35)
    randomize_params(model35, seed=808)
    dir35 = DUMMY_ROOT / "dummy_qwen3_5_vl"
    dir35.mkdir(parents=True, exist_ok=True)
    model35.save_pretrained(dir35, safe_serialization=True)
    write_dummy_tokenizer(dir35)

    hf35 = run_hf_multimodal(model35, prompt_ids, pixels, grid_thw, decode_steps=3)
    for dev in devices:
        kv = "f16" if dev == "vulkan" else "f32"
        rs35 = run_rust_multimodal(dir35, prompt_ids, pixels.numpy(), grid, 3, dev, kv)
        compare(f"qwen3_5_vl [{dev}/{kv}]", hf35, rs35, tol=2e-2 if kv == "f16" else 5e-3)

    # 2. Qwen4-35B-A3B Multimodal (Vision ViT + 3D mRoPE + 4-stream HC + Gated DeltaNet + QSA + PLE)
    print("\n=== dummy_qwen4_35b_a3b_vl (Multimodal Vision + 3D mRoPE + HC + QSA + PLE) ===")
    vcfg4 = Qwen4ExpVisionConfig(
        depth=2,
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        in_channels=in_ch,
        patch_size=patch_size,
        spatial_merge_size=2,
        temporal_patch_size=temporal_patch,
        out_hidden_size=64,
        num_position_embeddings=16,
        rope_parameters={"rope_type": "axial", "rope_theta": 10000.0},
    )
    tcfg4 = Qwen4ExpTextConfig(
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
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1],
        },
        tie_word_embeddings=False,
        eos_token_id=EOS_ID,
        pad_token_id=PAD_ID,
    )
    cfg4 = Qwen4ExpConfig(
        text_config=tcfg4,
        vision_config=vcfg4,
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
        vision_start_token_id=VISION_START_ID,
        vision_end_token_id=VISION_END_ID,
        tie_word_embeddings=False,
    )
    model4 = Qwen4ExpForConditionalGeneration(cfg4)
    randomize_params(model4, seed=909)
    dir4 = DUMMY_ROOT / "dummy_qwen4_vl"
    dir4.mkdir(parents=True, exist_ok=True)
    model4.save_pretrained(dir4, safe_serialization=True)
    write_dummy_tokenizer(dir4)

    hf4 = run_hf_multimodal(model4, prompt_ids, pixels, grid_thw, decode_steps=3)
    for dev in devices:
        kv = "f16" if dev == "vulkan" else "f32"
        rs4 = run_rust_multimodal(dir4, prompt_ids, pixels.numpy(), grid, 3, dev, kv)
        compare(f"qwen4_vl [{dev}/{kv}]", hf4, rs4, tol=2e-2 if kv == "f16" else 5e-3)


def attach_mtp_weights(model_dir: Path, hidden: int, nh: int, nkvh: int, hd: int, inter: int, zero_centered: bool, seed: int) -> None:
    """Append realistic `mtp.*` weights to a SafeTensors model directory."""
    st_path = model_dir / "model.safetensors"
    tensors = load_file(st_path)
    g = torch.Generator().manual_seed(seed)
    base = 0.0 if zero_centered else 1.0
    tensors["mtp.pre_fc_norm_embedding.weight"] = base + 0.1 * torch.randn(hidden, generator=g)
    tensors["mtp.pre_fc_norm_hidden.weight"] = base + 0.1 * torch.randn(hidden, generator=g)
    tensors["mtp.fc.weight"] = 0.05 * torch.randn(hidden, 2 * hidden, generator=g)
    tensors["mtp.norm.weight"] = base + 0.1 * torch.randn(hidden, generator=g)
    lp = "mtp.layers.0"
    tensors[f"{lp}.input_layernorm.weight"] = base + 0.1 * torch.randn(hidden, generator=g)
    tensors[f"{lp}.post_attention_layernorm.weight"] = base + 0.1 * torch.randn(hidden, generator=g)
    q_mult = 2 if zero_centered else 1
    tensors[f"{lp}.self_attn.q_proj.weight"] = 0.05 * torch.randn(nh * hd * q_mult, hidden, generator=g)
    tensors[f"{lp}.self_attn.k_proj.weight"] = 0.05 * torch.randn(nkvh * hd, hidden, generator=g)
    tensors[f"{lp}.self_attn.v_proj.weight"] = 0.05 * torch.randn(nkvh * hd, hidden, generator=g)
    tensors[f"{lp}.self_attn.o_proj.weight"] = 0.05 * torch.randn(hidden, nh * hd, generator=g)
    tensors[f"{lp}.self_attn.q_norm.weight"] = base + 0.1 * torch.randn(hd, generator=g)
    tensors[f"{lp}.self_attn.k_norm.weight"] = base + 0.1 * torch.randn(hd, generator=g)
    tensors[f"{lp}.mlp.gate_proj.weight"] = 0.05 * torch.randn(inter, hidden, generator=g)
    tensors[f"{lp}.mlp.up_proj.weight"] = 0.05 * torch.randn(inter, hidden, generator=g)
    tensors[f"{lp}.mlp.down_proj.weight"] = 0.05 * torch.randn(hidden, inter, generator=g)
    save_file(tensors, st_path)


def test_mtp(devices: list[str]) -> None:
    print("\n=== Lossless MTP Speculative Decoding Verification ===")
    prompt = [5, 17, 42, 99, 12]
    steps = 8

    # 1. Qwen3 + MTP (standard KV cache truncation rollback)
    q3_dir = DUMMY_ROOT / "dummy_qwen3_mtp"
    q3_dir.mkdir(parents=True, exist_ok=True)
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
    m3 = Qwen3ForCausalLM(cfg_q3)
    randomize_params(m3, seed=606)
    m3.save_pretrained(q3_dir, safe_serialization=True)
    write_dummy_tokenizer(q3_dir)
    attach_mtp_weights(q3_dir, 64, 4, 2, 32, 128, zero_centered=False, seed=607)

    # 2. Qwen3.5-35B-A3B + MTP (hybrid Gated DeltaNet snapshot + replay rollback!)
    q35_dir = DUMMY_ROOT / "dummy_qwen3_5_mtp"
    q35_dir.mkdir(parents=True, exist_ok=True)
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
    m35 = Qwen3_5MoeForCausalLM(cfg_q35)
    randomize_params(m35, seed=707)
    m35.save_pretrained(q35_dir, safe_serialization=True)
    write_dummy_tokenizer(q35_dir)
    attach_mtp_weights(q35_dir, 64, 4, 2, 32, 128, zero_centered=True, seed=708)

    for name, mdir in [("qwen3_mtp", q3_dir), ("qwen3_5_mtp", q35_dir)]:
        for dev in devices:
            # Standard greedy (no MTP)
            with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf1, tempfile.NamedTemporaryFile(
                suffix=".txt", delete=False
            ) as tf2:
                p_std = Path(tf1.name)
                p_mtp = Path(tf2.name)
            try:
                res1 = subprocess.run(
                    [
                        str(RUST_BIN), "dump-logits",
                        "--model", str(mdir),
                        "--tokens", ",".join(str(x) for x in prompt),
                        "--out", str(p_std),
                        "--device", dev,
                        "--kv-type", "f32",
                        "--decode-steps", str(steps - 1),
                    ],
                    capture_output=True, text=True,
                )
                assert res1.returncode == 0, res1.stderr
                std_logits = np.fromfile(p_std, dtype=np.float32).reshape(steps, VOCAB_SIZE)
                std_toks = [int(np.argmax(row)) for row in std_logits]

                res2 = subprocess.run(
                    [
                        str(RUST_BIN), "dump-logits",
                        "--model", str(mdir),
                        "--tokens", ",".join(str(x) for x in prompt),
                        "--out", str(p_mtp),
                        "--device", dev,
                        "--kv-type", "f32",
                        "--decode-steps", str(steps),
                        "--mtp", "3",
                    ],
                    capture_output=True, text=True,
                )
                assert res2.returncode == 0, res2.stderr
                lines = p_mtp.read_text().strip().splitlines()
                mtp_toks = [int(x) for x in lines[0].split(",") if x]
                acc_info = lines[1] if len(lines) > 1 else ""
                assert mtp_toks == std_toks, f"{name} [{dev}] MTP mismatch: std={std_toks} vs mtp={mtp_toks}"
                print(f"  [PASS] {name} [{dev}/mtp=3] lossless exact match: {mtp_toks} ({acc_info})")
            finally:
                p_std.unlink(missing_ok=True)
                p_mtp.unlink(missing_ok=True)


def main() -> None:
    if not RUST_BIN.exists():
        print(f"Release binary not found at {RUST_BIN}", file=sys.stderr)
        sys.exit(1)
    devices = ["cpu"]
    if subprocess.run(["which", "vulkaninfo"], capture_output=True).returncode == 0:
        devices.append("vulkan")
    test_multimodal(devices)
    test_mtp(devices)
    print("\nALL MULTIMODAL (VISION + 3D mRoPE) AND LOSSLESS MTP TESTS PASSED!")


if __name__ == "__main__":
    main()

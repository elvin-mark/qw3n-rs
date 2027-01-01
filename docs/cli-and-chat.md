# CLI, Model Hub & Interactive Chat Reference

## Subcommands

| Command | Purpose |
|---|---|
| `qw3n run` | Single-shot generation with automatic Qwen ChatML templating |
| `qw3n chat` | Interactive multi-turn ChatML REPL with persistent KV/recurrent state |
| `qw3n pull` | Download and cache GGUF models (and companion `mmproj`) from HuggingFace |
| `qw3n info` | Inspect model architecture, dimensions, MoE/HC/QSA/PLE/Vision/MTP metadata |
| `qw3n dump-logits` | Dump raw FP32 logits to binary file for cross-validation |

---

## Built-in Model Aliases

Aliases resolve automatically in `run`, `chat`, `pull`, and `info` (cached in `$QW3N_CACHE_DIR` or `~/.cache/qw3n/models`). Append `:QUANT` (e.g. `qwen3.5-35b-a3b:IQ4_XS`) to select any quantization from the repo.

| Alias | Short Aliases | HuggingFace Repo | Default Quant |
|---|---|---|---|
| `qwen2.5-0.5b` | `2.5-0.5b`, `qwen2.5-0.5b-it` | `Qwen/Qwen2.5-0.5B-Instruct-GGUF` | `Q4_K_M` |
| `qwen2.5-3b` | `2.5-3b`, `qwen2.5-3b-it` | `Qwen/Qwen2.5-3B-Instruct-GGUF` | `Q4_K_M` |
| `qwen2.5-7b` | `2.5-7b`, `qwen2.5`, `qwen2.5-7b-it` | `Qwen/Qwen2.5-7B-Instruct-GGUF` | `Q4_K_M` |
| `qwen3-0.6b` | `3-0.6b` | `Qwen/Qwen3-0.6B-GGUF` | `Q8_0` |
| `qwen3-4b` | `3-4b` | `Qwen/Qwen3-4B-GGUF` | `Q4_K_M` |
| `qwen3-8b` | `3-8b`, `qwen3` | `Qwen/Qwen3-8B-GGUF` | `Q4_K_M` |
| `qwen3-30b-a3b` | `30b-a3b`, `3-30b-a3b`, `qwen3-moe` | `Qwen/Qwen3-30B-A3B-GGUF` | `Q4_K_M` |
| `qwen3.5-9b` | `3.5-9b`, `qwen3.5` | `unsloth/Qwen3.5-9B-GGUF` | `Q4_K_M` |
| `qwen3.5-35b-a3b` | `35b-a3b`, `3.5-35b-a3b`, `qwen3.5-moe` | `unsloth/Qwen3.5-35B-A3B-GGUF` | `Q4_K_M` |
| `qwen4-35b-a3b` | `4-35b-a3b`, `qwen4`, `qwen4-moe` | `unsloth/Qwen4-35B-A3B-GGUF` | `Q4_K_M` |

You can also pass any `org/repo[:QUANT]`, `hf://org/repo[:QUANT]`, `https://...` URL, local `.gguf` file (including shard 1 of split GGUFs), or SafeTensors directory. Set `HF_TOKEN` for gated/private repos.

---

## Prompt Templating & Thinking Mode

- **`qw3n run`** automatically wraps `--prompt` in Qwen's official ChatML format (`<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`) whenever the tokenizer defines ChatML tokens and the prompt does not already contain `<|im_start|>`.
- On **Qwen3 / Qwen3.5 / Qwen4** models (which define `<think>` / `</think>`):
  - **Default (no `--think`)**: Prefills `<think>\n\n</think>\n\n` so the model responds directly.
  - **`--think`**: Prefills `<think>\n` so the model emits its full reasoning chain before answering.
- **`--raw`**: Disables automatic ChatML wrapping for raw text completion or benchmarking.
- **`--system TEXT`**: Prepends a `<|im_start|>system\n...<|im_end|>\n` block.

---

## Sampling & Runtime Options

```text
--device auto|cpu|gpu|cuda|metal|vulkan   Compute backend (default: auto)
--kv-type f16|f32|q8_0                    KV cache precision (default: f16)
--max-tokens N                            Max tokens to generate (default: 128)
--ctx-size N                              Max context length (default: 4096)
--temp F                                  Sampling temperature (default: 0.0 greedy)
--top-k N                                 Top-k sampling (default: 40)
--top-p F                                 Top-p nucleus sampling (default: 0.95)
--min-p F                                 Min-p sampling threshold (default: 0.0)
--repeat-penalty F                        Repetition penalty (default: 1.0)
--seed N                                  RNG seed for sampling (default: 42)
--threads N                               CPU thread count override
--cpu-moe                                 Offload all routed MoE experts to CPU RAM
--n-cpu-moe N                             Offload last N MoE layers' experts to CPU RAM
--no-auto-offload                         Disable automatic CUDA VRAM spill
--image PATH                              Attach image (JPEG/PNG/BMP/PPM)
--mmproj SPEC|PATH                        Sidecar vision projector (.gguf/.safetensors/dir)
--no-mmproj                               Skip auto-attaching companion mmproj
--mtp K                                   Enable lossless MTP speculative decoding (K drafts)
--mtp-model PATH                          Sidecar MTP drafter weights
```

---

## Interactive `qw3n chat` REPL

```bash
qw3n chat --model qwen3.5-9b --temp 0.6 --top-p 0.95 --top-k 20
```

In-chat slash commands:
- `/help` — Show available commands
- `/reset` (or `/clear`) — Clear conversation history and KV/recurrent cache
- `/system <TEXT>` — Set a new system prompt and reset conversation
- `/image <PATH>` — Attach an image to the next user turn
- `/think` — Toggle Qwen thinking mode on/off
- `/stats` — Show current context length and last turn prefill/decode tok/s
- `/quit` (or `/exit`) — Exit chat

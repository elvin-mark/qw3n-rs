use std::io::Write;
use std::path::PathBuf;

use crate::backend::{Backend, DevicePreference};
use crate::error::{Error, Result};
use crate::model::cache::KvCacheType;
use crate::model::generate::{generate, SamplingParams};
use crate::model::loader::load_model_and_tokenizer;

fn parse_device(s: &str) -> Result<DevicePreference> {
    match s.to_ascii_lowercase().as_str() {
        "auto" => Ok(DevicePreference::Auto),
        "cpu" => Ok(DevicePreference::Cpu),
        "gpu" => Ok(DevicePreference::Gpu),
        "cuda" => Ok(DevicePreference::Cuda),
        "metal" => Ok(DevicePreference::Metal),
        "vulkan" => Ok(DevicePreference::Vulkan),
        _ => Err(Error::InvalidArg(format!("unknown device '{s}'"))),
    }
}

fn usage() {
    eprintln!(
        "qw3n — Zero-dependency pure-Rust Qwen inference engine (Qwen2.5 -> Qwen4-35B-A3B)\n\n\
         USAGE:\n\
           qw3n run --model <DIR|GGUF> --prompt <TEXT> [OPTIONS]\n\
           qw3n dump-logits --model <DIR|GGUF> --tokens <CSV> --out <PATH> [OPTIONS]\n\
           qw3n info --model <DIR|GGUF>\n\n\
         OPTIONS:\n\
           --device auto|cpu|gpu|cuda|metal|vulkan   Compute backend (default: auto)\n\
           --kv-type f16|f32|q8_0                    KV cache precision (default: f16)\n\
           --max-tokens N                            Max tokens to generate (default: 128)\n\
           --ctx-size N                              Max context length (default: 4096)\n\
           --temp F                                  Sampling temperature (default: 0.0 greedy)\n\
           --top-k N                                 Top-k sampling (default: 40)\n\
           --top-p F                                 Top-p nucleus sampling (default: 0.95)\n\
           --threads N                               CPU thread count\n\
           --decode-steps N                          Extra autoregressive steps for dump-logits"
    );
}

pub fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 || args[1] == "--help" || args[1] == "-h" {
        usage();
        return Ok(());
    }
    let cmd = args[1].as_str();

    let mut model_path: Option<PathBuf> = None;
    let mut prompt = String::new();
    let mut tokens_csv = String::new();
    let mut out_path: Option<PathBuf> = None;
    let mut device = DevicePreference::Auto;
    let mut kv_type = KvCacheType::F16;
    let mut ctx_size = 4096usize;
    let mut decode_steps = 0usize;
    let mut all_logits = false;
    let mut threads: Option<usize> = None;
    let mut sampling = SamplingParams::default();

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => {
                i += 1;
                model_path = Some(PathBuf::from(
                    args.get(i).ok_or_else(|| Error::InvalidArg("missing --model".into()))?,
                ));
            }
            "--prompt" | "-p" => {
                i += 1;
                prompt = args
                    .get(i)
                    .ok_or_else(|| Error::InvalidArg("missing --prompt".into()))?
                    .clone();
            }
            "--tokens" => {
                i += 1;
                tokens_csv = args
                    .get(i)
                    .ok_or_else(|| Error::InvalidArg("missing --tokens".into()))?
                    .clone();
            }
            "--out" | "-o" => {
                i += 1;
                out_path = Some(PathBuf::from(
                    args.get(i).ok_or_else(|| Error::InvalidArg("missing --out".into()))?,
                ));
            }
            "--device" | "-d" => {
                i += 1;
                device = parse_device(
                    args.get(i).ok_or_else(|| Error::InvalidArg("missing --device".into()))?,
                )?;
            }
            "--kv-type" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| Error::InvalidArg("missing --kv-type".into()))?;
                kv_type = KvCacheType::parse(s)
                    .ok_or_else(|| Error::InvalidArg(format!("unknown kv-type '{s}'")))?;
            }
            "--max-tokens" => {
                i += 1;
                sampling.max_new_tokens = args
                    .get(i)
                    .ok_or_else(|| Error::InvalidArg("missing --max-tokens".into()))?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --max-tokens".into()))?;
            }
            "--ctx-size" => {
                i += 1;
                ctx_size = args
                    .get(i)
                    .ok_or_else(|| Error::InvalidArg("missing --ctx-size".into()))?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --ctx-size".into()))?;
            }
            "--temp" => {
                i += 1;
                sampling.temperature = args
                    .get(i)
                    .ok_or_else(|| Error::InvalidArg("missing --temp".into()))?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --temp".into()))?;
            }
            "--top-k" => {
                i += 1;
                sampling.top_k = args
                    .get(i)
                    .ok_or_else(|| Error::InvalidArg("missing --top-k".into()))?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --top-k".into()))?;
            }
            "--top-p" => {
                i += 1;
                sampling.top_p = args
                    .get(i)
                    .ok_or_else(|| Error::InvalidArg("missing --top-p".into()))?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --top-p".into()))?;
            }
            "--threads" => {
                i += 1;
                threads = Some(
                    args.get(i)
                        .ok_or_else(|| Error::InvalidArg("missing --threads".into()))?
                        .parse()
                        .map_err(|_| Error::InvalidArg("invalid --threads".into()))?,
                );
            }
            "--decode-steps" => {
                i += 1;
                decode_steps = args
                    .get(i)
                    .ok_or_else(|| Error::InvalidArg("missing --decode-steps".into()))?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --decode-steps".into()))?;
            }
            "--all-logits" => {
                all_logits = true;
            }
            other => {
                return Err(Error::InvalidArg(format!("unknown flag '{other}'")));
            }
        }
        i += 1;
    }

    let model_path = model_path.ok_or_else(|| Error::InvalidArg("--model is required".into()))?;
    let mut backend = Backend::new(device)?;
    if let Some(t) = threads {
        if let Backend::Cpu { ref mut num_threads } = backend {
            *num_threads = t.max(1);
        }
    }

    match cmd {
        "info" => {
            let (model, tok) = load_model_and_tokenizer(&model_path, backend)?;
            let c = &model.config;
            println!("Architecture: {}", c.arch.name());
            println!("Backend:      {}", model.backend.name());
            println!("Vocab:        {} (tokenizer: {})", c.vocab_size, tok.vocab_size());
            println!(
                "Layers:       {} | Hidden: {} | Heads: {}/{} (hd={})",
                c.num_hidden_layers,
                c.hidden_size,
                c.num_attention_heads,
                c.num_key_value_heads,
                c.head_dim
            );
            if c.num_experts > 0 {
                println!(
                    "MoE:          {} experts (top-{}, inter={}, shared={})",
                    c.num_experts,
                    c.num_experts_per_tok,
                    c.moe_intermediate_size,
                    c.shared_expert_intermediate_size
                );
            }
            if c.has_hyper_connections() {
                println!("Qwen4 HC:     hc_count={}, hc_lowrank={}", c.hc_count, c.hc_lowrank);
            }
            if c.has_qsa() {
                println!(
                    "Qwen4 QSA:    heads={}, hd={}, budget={}, ratio={}",
                    c.indexer_n_heads,
                    c.indexer_head_dim,
                    c.indexer_budget,
                    c.indexer_compress_ratio
                );
            }
            if !c.ple_layer_ids.is_empty() {
                println!("Qwen4 PLE:    layers={:?}", c.ple_layer_ids);
            }
            Ok(())
        }
        "run" => {
            let (model, tok) = load_model_and_tokenizer(&model_path, backend)?;
            eprintln!(
                "Loaded {} on {}",
                model.config.arch.name(),
                model.backend.name()
            );
            let prompt_ids = tok.encode(&prompt, false);
            let mut cache = model.new_cache(kv_type, ctx_size);
            let (_, stats) = generate(&model, &tok, &mut cache, &prompt_ids, &sampling, |id| {
                print!("{}", tok.decode(&[id], false));
                let _ = std::io::stdout().flush();
            })?;
            println!();
            eprintln!(
                "[prefill: {} tok @ {:.1} tok/s | decode: {} tok @ {:.1} tok/s]",
                stats.prompt_tokens,
                stats.prefill_tok_s(),
                stats.generated_tokens,
                stats.decode_tok_s()
            );
            Ok(())
        }
        "dump-logits" => {
            let (model, _tok) = load_model_and_tokenizer(&model_path, backend)?;
            let ids: Vec<u32> = tokens_csv
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| {
                    s.trim()
                        .parse::<u32>()
                        .map_err(|_| Error::InvalidArg(format!("invalid token id '{s}'")))
                })
                .collect::<Result<_>>()?;
            if ids.is_empty() {
                return Err(Error::InvalidArg("--tokens must contain at least one id".into()));
            }
            let out_path = out_path.ok_or_else(|| Error::InvalidArg("--out is required".into()))?;
            let mut cache = model.new_cache(kv_type, ctx_size);

            let mut dumped: Vec<f32> = Vec::new();
            let first_logits = model.forward(&ids, &mut cache, all_logits)?;
            dumped.extend_from_slice(&first_logits);

            // Optional greedy autoregressive KV-cached decode steps
            let vocab = model.config.vocab_size;
            let mut last_slice = &first_logits[first_logits.len() - vocab..];
            let mut step_logits: Vec<f32>;
            for _ in 0..decode_steps {
                let mut best_i = 0u32;
                let mut best_v = f32::NEG_INFINITY;
                for (idx, &v) in last_slice.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_i = idx as u32;
                    }
                }
                step_logits = model.forward(&[best_i], &mut cache, false)?;
                dumped.extend_from_slice(&step_logits);
                last_slice = &step_logits;
            }

            let raw_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(dumped.as_ptr() as *const u8, dumped.len() * 4)
            };
            std::fs::write(&out_path, raw_bytes)?;
            Ok(())
        }
        other => Err(Error::InvalidArg(format!("unknown subcommand '{other}'"))),
    }
}

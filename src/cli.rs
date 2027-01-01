use std::io::Write;
use std::path::PathBuf;

use crate::backend::{Backend, DevicePreference};
use crate::error::{Error, Result};
use crate::hub;
use crate::model::cache::KvCacheType;
use crate::model::generate::{generate, generate_with_mtp, SamplingParams};
use crate::model::loader::{load_model_and_tokenizer_with_options, LoadOptions};
use crate::tokenizer::Utf8Stream;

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
           qw3n run --model <SPEC|DIR|GGUF> --prompt <TEXT> [OPTIONS]\n\
           qw3n chat --model <SPEC|DIR|GGUF> [--system TEXT] [--think] [OPTIONS]\n\
           qw3n pull <SPEC> [--quant Q4_K_M] [--no-mmproj] [--list] [--force]\n\
           qw3n dump-logits --model <SPEC|DIR|GGUF> --tokens <CSV> --out <PATH> [OPTIONS]\n\
           qw3n info --model <SPEC|DIR|GGUF>\n\n\
         MODEL ALIASES:\n\
           qwen2.5-0.5b, qwen2.5-3b, qwen2.5-7b, qwen3-0.6b, qwen3-4b, qwen3-8b,\n\
           qwen3-30b-a3b, qwen3.5-9b, qwen3.5-35b-a3b, qwen4-35b-a3b (or org/repo[:QUANT])\n\n\
         OPTIONS:\n\
           --device auto|cpu|gpu|cuda|metal|vulkan   Compute backend (default: auto)\n\
           --kv-type f16|f32|q8_0                    KV cache precision (default: f16)\n\
           --max-tokens N                            Max tokens to generate (default: 128)\n\
           --ctx-size N                              Max context length (default: 4096)\n\
           --temp F                                  Sampling temperature (default: 0.0 greedy)\n\
           --top-k N                                 Top-k sampling (default: 40)\n\
           --top-p F                                 Top-p nucleus sampling (default: 0.95)\n\
           --min-p F                                 Min-p sampling threshold (default: 0.0)\n\
           --repeat-penalty F                        Repetition penalty (default: 1.0)\n\
           --seed N                                  RNG seed for sampling (default: 42)\n\
           --threads N                               CPU thread count\n\
           --cpu-moe                                 Offload all routed MoE experts to CPU RAM (fits 35B-A3B in <8GB VRAM)\n\
           --n-cpu-moe N                             Offload the last N MoE layers' routed experts to CPU RAM\n\
           --no-auto-offload                         Disable automatic CUDA VRAM-budget MoE spill to CPU RAM\n\
           --system TEXT                             System prompt (for run/chat)\n\
           --think                                   Enable Qwen thinking mode (for run/chat)\n\
           --raw                                     Disable automatic ChatML template in run\n\
           --no-color                                Disable ANSI colors (for chat)\n\
           --image PATH                              Image file (PNG/JPEG/BMP/PPM) for multimodal run/chat\n\
           --mmproj SPEC|PATH                        Sidecar vision projector (alias, HF spec, .gguf, .safetensors, or dir)\n\
           --no-mmproj                               Skip auto-attaching companion mmproj for aliases/HF specs\n\
           --mtp K                                   Enable MTP speculative decoding with K draft tokens\n\
           --mtp-model PATH                          Sidecar MTP drafter weights (.gguf, .safetensors, or dir)\n\
           --pixels-bin PATH                         Raw f32 patch pixels (for cross-validation)\n\
           --grid-thw T,H,W                          Image grid_thw (for cross-validation)\n\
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
    if cmd == "pull" {
        return hub::cmd_pull(&args[2..]);
    }

    let mut model_spec: Option<String> = None;
    let mut prompt = String::new();
    let mut tokens_csv = String::new();
    let mut out_path: Option<PathBuf> = None;
    let mut device = DevicePreference::Auto;
    let mut kv_type = KvCacheType::F16;
    let mut ctx_size = 4096usize;
    let mut decode_steps = 0usize;
    let mut all_logits = false;
    let mut threads: Option<usize> = None;
    let mut image_path: Option<PathBuf> = None;
    let mut mmproj_spec: Option<String> = None;
    let mut no_mmproj = false;
    let mut mtp_model_path: Option<PathBuf> = None;
    let mut pixels_bin: Option<PathBuf> = None;
    let mut grid_thw: Vec<[usize; 3]> = Vec::new();
    let mut mtp_k: usize = 0;
    let mut system_prompt: Option<String> = None;
    let mut think = false;
    let mut raw_prompt = false;
    let mut no_color = false;
    let mut load_opts = LoadOptions::default();
    let mut sampling = SamplingParams::default();

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => {
                i += 1;
                model_spec = Some(
                    args.get(i)
                        .ok_or_else(|| Error::InvalidArg("missing --model".into()))?
                        .clone(),
                );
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
            "--min-p" => {
                i += 1;
                sampling.min_p = args
                    .get(i)
                    .ok_or_else(|| Error::InvalidArg("missing --min-p".into()))?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --min-p".into()))?;
            }
            "--repeat-penalty" => {
                i += 1;
                sampling.repeat_penalty = args
                    .get(i)
                    .ok_or_else(|| Error::InvalidArg("missing --repeat-penalty".into()))?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --repeat-penalty".into()))?;
            }
            "--seed" => {
                i += 1;
                sampling.seed = args
                    .get(i)
                    .ok_or_else(|| Error::InvalidArg("missing --seed".into()))?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --seed".into()))?;
            }
            "--raw" => {
                raw_prompt = true;
            }
            "--cpu-moe" => {
                load_opts.cpu_moe = true;
            }
            "--n-cpu-moe" => {
                i += 1;
                load_opts.n_cpu_moe = Some(
                    args.get(i)
                        .ok_or_else(|| Error::InvalidArg("missing --n-cpu-moe".into()))?
                        .parse()
                        .map_err(|_| Error::InvalidArg("invalid --n-cpu-moe".into()))?,
                );
            }
            "--no-auto-offload" => {
                load_opts.auto_vram_offload = false;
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
            "--image" => {
                i += 1;
                image_path = Some(PathBuf::from(
                    args.get(i).ok_or_else(|| Error::InvalidArg("missing --image".into()))?,
                ));
            }
            "--mmproj" => {
                i += 1;
                mmproj_spec = Some(
                    args.get(i)
                        .ok_or_else(|| Error::InvalidArg("missing --mmproj".into()))?
                        .clone(),
                );
            }
            "--no-mmproj" => {
                no_mmproj = true;
            }
            "--mtp-model" => {
                i += 1;
                mtp_model_path = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| Error::InvalidArg("missing --mtp-model".into()))?,
                ));
            }
            "--pixels-bin" => {
                i += 1;
                pixels_bin = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| Error::InvalidArg("missing --pixels-bin".into()))?,
                ));
            }
            "--grid-thw" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| Error::InvalidArg("missing --grid-thw".into()))?;
                let parts: Vec<usize> = s
                    .split(',')
                    .map(|p| {
                        p.trim()
                            .parse::<usize>()
                            .map_err(|_| Error::InvalidArg(format!("invalid grid-thw '{s}'")))
                    })
                    .collect::<Result<_>>()?;
                if parts.len() != 3 {
                    return Err(Error::InvalidArg("--grid-thw expects T,H,W".into()));
                }
                grid_thw.push([parts[0], parts[1], parts[2]]);
            }
            "--mtp" => {
                i += 1;
                mtp_k = args
                    .get(i)
                    .ok_or_else(|| Error::InvalidArg("missing --mtp".into()))?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --mtp".into()))?;
            }
            "--system" => {
                i += 1;
                system_prompt = Some(
                    args.get(i)
                        .ok_or_else(|| Error::InvalidArg("missing --system".into()))?
                        .clone(),
                );
            }
            "--think" => {
                think = true;
            }
            "--no-color" => {
                no_color = true;
            }
            other => {
                return Err(Error::InvalidArg(format!("unknown flag '{other}'")));
            }
        }
        i += 1;
    }

    let model_spec = model_spec.ok_or_else(|| Error::InvalidArg("--model is required".into()))?;
    let (model_path, auto_mmproj) = hub::resolve_model_path_and_mmproj(
        std::path::Path::new(&model_spec),
        !no_mmproj && mmproj_spec.is_none(),
    )?;
    let mmproj_path = if let Some(ms) = &mmproj_spec {
        Some(hub::resolve_mmproj_path(std::path::Path::new(ms))?)
    } else {
        auto_mmproj
    };

    let mut backend = Backend::new(device)?;
    if let Some(t) = threads {
        if let Backend::Cpu { ref mut num_threads } = backend {
            *num_threads = t.max(1);
        }
    }

    let load_with_sidecars = |backend: Backend| -> Result<(crate::model::QwenModel, crate::tokenizer::Tokenizer)> {
        let (mut model, tok) =
            load_model_and_tokenizer_with_options(&model_path, backend, load_opts)?;
        if let Some(mp) = &mmproj_path {
            model.load_mmproj(mp)?;
        }
        if let Some(mtp_p) = &mtp_model_path {
            model.load_mtp(mtp_p)?;
        }
        Ok((model, tok))
    };

    match cmd {
        "info" => {
            let (model, tok) = load_with_sidecars(backend)?;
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
            if let Some(v) = &model.vision {
                println!(
                    "Vision ViT:   depth={}, hidden={}, heads={}, patch={}, merge={}",
                    v.config.depth,
                    v.config.hidden_size,
                    v.config.num_heads,
                    v.config.patch_size,
                    v.config.spatial_merge_size
                );
            }
            if let Some(m) = &model.mtp {
                println!("MTP Drafter:  {} layer(s)", m.layers.len());
            }
            Ok(())
        }
        "chat" => {
            let (model, tok) = load_with_sidecars(backend)?;
            crate::chat::run_chat(
                &model,
                &tok,
                crate::chat::ChatOptions {
                    system_prompt,
                    think,
                    no_color,
                    kv_type,
                    ctx_size,
                    mtp_k,
                    initial_image: image_path,
                    sampling,
                },
            )
        }
        "run" => {
            let (model, tok) = load_with_sidecars(backend)?;
            eprintln!(
                "Loaded {} on {}",
                model.config.arch.name(),
                model.backend.name()
            );
            let use_chatml =
                !raw_prompt && !prompt.contains("<|im_start|>") && crate::chat::supports_chatml(&tok);
            let formatted_prompt = if use_chatml {
                crate::chat::format_chatml_prompt(
                    &tok,
                    &prompt,
                    system_prompt.as_deref(),
                    think,
                )
            } else {
                prompt.clone()
            };
            let mut prompt_ids = tok.encode(&formatted_prompt, false);
            let mut cache = model.new_cache(kv_type, ctx_size);
            if let Some(img_p) = &image_path {
                let vis = model.vision.as_ref().ok_or_else(|| {
                    Error::Model("model has no vision encoder for --image".into())
                })?;
                let img = crate::media::image::RgbImage::load_file(img_p)?;
                let (patches, thw) = crate::model::vision::preprocess_image_for_qwen(
                    &img.data,
                    img.width,
                    img.height,
                    &vis.config,
                    448,
                );
                let merge = vis.config.spatial_merge_size;
                let n_img_toks = (thw[0] * thw[1] * thw[2]) / (merge * merge);
                let mut mm_ids = Vec::with_capacity(n_img_toks + prompt_ids.len() + 2);
                if use_chatml {
                    let mut prefix = String::new();
                    if let Some(sys) = system_prompt.as_deref().map(str::trim).filter(|v| !v.is_empty()) {
                        prefix.push_str("<|im_start|>system\n");
                        prefix.push_str(sys);
                        prefix.push_str("<|im_end|>\n");
                    }
                    prefix.push_str("<|im_start|>user\n");
                    mm_ids.extend_from_slice(&tok.encode(&prefix, false));
                    mm_ids.push(model.config.vision_start_token_id);
                    mm_ids.resize(mm_ids.len() + n_img_toks, model.config.image_token_id);
                    mm_ids.push(model.config.vision_end_token_id);
                    let mut suffix = format!("{prompt}<|im_end|>\n<|im_start|>assistant\n");
                    if crate::chat::supports_think(&tok) {
                        if think {
                            suffix.push_str("<think>\n");
                        } else {
                            suffix.push_str("<think>\n\n</think>\n\n");
                        }
                    }
                    mm_ids.extend_from_slice(&tok.encode(&suffix, false));
                } else {
                    mm_ids.push(model.config.vision_start_token_id);
                    mm_ids.resize(1 + n_img_toks, model.config.image_token_id);
                    mm_ids.push(model.config.vision_end_token_id);
                    mm_ids.extend_from_slice(&prompt_ids);
                }
                prompt_ids = mm_ids;
                let _ = model.forward_multimodal(
                    &prompt_ids,
                    Some(&patches),
                    &[thw],
                    &mut cache,
                    false,
                )?;
                let mut utf8 = Utf8Stream::new();
                if use_chatml && think && crate::chat::supports_think(&tok) {
                    println!("<think>");
                }
                // Continue greedy/sampled generation from the last token
                let last_tok = *prompt_ids.last().unwrap_or(&0);
                let (_, stats) = generate(&model, &tok, &mut cache, &[last_tok], &sampling, |id| {
                    let s = utf8.push_token(&tok, id, false);
                    if !s.is_empty() {
                        print!("{s}");
                        let _ = std::io::stdout().flush();
                    }
                })?;
                let rem = utf8.flush();
                if !rem.is_empty() {
                    print!("{rem}");
                }
                println!();
                eprintln!(
                    "[multimodal decode: {} tok @ {:.1} tok/s]",
                    stats.generated_tokens,
                    stats.decode_tok_s()
                );
                return Ok(());
            }

            let mut utf8 = Utf8Stream::new();
            if use_chatml && think && crate::chat::supports_think(&tok) {
                println!("<think>");
            }
            if mtp_k > 0 && model.mtp.is_some() {
                let (_, mstats) = generate_with_mtp(
                    &model,
                    &tok,
                    &mut cache,
                    &prompt_ids,
                    sampling.max_new_tokens,
                    mtp_k,
                    |id| {
                        let s = utf8.push_token(&tok, id, false);
                        if !s.is_empty() {
                            print!("{s}");
                            let _ = std::io::stdout().flush();
                        }
                    },
                )?;
                let rem = utf8.flush();
                if !rem.is_empty() {
                    print!("{rem}");
                }
                println!();
                eprintln!(
                    "[MTP k={mtp_k} | accepted {}/{} ({:.1}%) | prefill: {:.1} tok/s | decode: {:.1} tok/s]",
                    mstats.total_accepted,
                    mstats.total_drafted,
                    if mstats.total_drafted > 0 {
                        100.0 * mstats.total_accepted as f64 / mstats.total_drafted as f64
                    } else {
                        0.0
                    },
                    mstats.gen.prefill_tok_s(),
                    mstats.gen.decode_tok_s()
                );
            } else {
                let (_, stats) = generate(&model, &tok, &mut cache, &prompt_ids, &sampling, |id| {
                    let s = utf8.push_token(&tok, id, false);
                    if !s.is_empty() {
                        print!("{s}");
                        let _ = std::io::stdout().flush();
                    }
                })?;
                let rem = utf8.flush();
                if !rem.is_empty() {
                    print!("{rem}");
                }
                println!();
                eprintln!(
                    "[prefill: {} tok @ {:.1} tok/s | decode: {} tok @ {:.1} tok/s]",
                    stats.prompt_tokens,
                    stats.prefill_tok_s(),
                    stats.generated_tokens,
                    stats.decode_tok_s()
                );
            }
            Ok(())
        }
        "dump-logits" => {
            let (model, tok) = load_with_sidecars(backend)?;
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

            if mtp_k > 0 && model.mtp.is_some() {
                let (gen_ids, mstats) = generate_with_mtp(
                    &model,
                    &tok,
                    &mut cache,
                    &ids,
                    decode_steps.max(1),
                    mtp_k,
                    |_| {},
                )?;
                let mut out_txt = gen_ids
                    .iter()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                out_txt.push_str(&format!(
                    "\naccepted={}/{}",
                    mstats.total_accepted, mstats.total_drafted
                ));
                std::fs::write(&out_path, out_txt)?;
                return Ok(());
            }

            let mut dumped: Vec<f32> = Vec::new();
            let first_logits = if let Some(pbin) = &pixels_bin {
                let raw = std::fs::read(pbin)?;
                let pixels: Vec<f32> = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                model.forward_multimodal(&ids, Some(&pixels), &grid_thw, &mut cache, all_logits)?
            } else {
                model.forward(&ids, &mut cache, all_logits)?
            };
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

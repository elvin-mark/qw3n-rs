//! Interactive multi-turn ChatML REPL (`qw3n chat`) with persistent KV/recurrent state reuse,
//! optional `--think` reasoning styling, `--image` attachment, and `--mtp` speculative decoding.

use std::io::{self, BufRead, Write};
use std::path::PathBuf;

use crate::error::Result;
use crate::media::image::RgbImage;
use crate::model::cache::KvCacheType;
use crate::model::generate::{generate, generate_with_mtp, SamplingParams};
use crate::model::vision::preprocess_image_for_qwen;
use crate::model::QwenModel;
use crate::tokenizer::{Tokenizer, Utf8Stream};

/// Returns true if the tokenizer defines Qwen ChatML delimiters (`<|im_start|>` and `<|im_end|>`).
pub fn supports_chatml(tok: &Tokenizer) -> bool {
    tok.token_id("<|im_start|>").is_some() && tok.token_id("<|im_end|>").is_some()
}

/// Returns true if the tokenizer defines Qwen3/3.5/4 thinking tags (`<think>` and `</think>`).
pub fn supports_think(tok: &Tokenizer) -> bool {
    tok.token_id("<think>").is_some() && tok.token_id("</think>").is_some()
}

/// Format a single-turn Qwen ChatML prompt matching `llama.cpp` / official Qwen Jinja templates.
/// On Qwen3/3.5/4 models (`supports_think`), appends `<think>\n` when `think == true` or
/// `<think>\n\n</think>\n\n` when `think == false` so the model responds directly.
pub fn format_chatml_prompt(
    tok: &Tokenizer,
    prompt: &str,
    system: Option<&str>,
    think: bool,
) -> String {
    let mut s = String::new();
    if let Some(sys) = system.map(str::trim).filter(|v| !v.is_empty()) {
        s.push_str("<|im_start|>system\n");
        s.push_str(sys);
        s.push_str("<|im_end|>\n");
    }
    s.push_str("<|im_start|>user\n");
    s.push_str(prompt);
    s.push_str("<|im_end|>\n<|im_start|>assistant\n");
    if supports_think(tok) {
        if think {
            s.push_str("<think>\n");
        } else {
            s.push_str("<think>\n\n</think>\n\n");
        }
    }
    s
}

pub struct ChatOptions {
    pub system_prompt: Option<String>,
    pub think: bool,
    pub no_color: bool,
    pub kv_type: KvCacheType,
    pub ctx_size: usize,
    pub mtp_k: usize,
    pub initial_image: Option<PathBuf>,
    pub sampling: SamplingParams,
}

fn print_chat_help() {
    println!(
        "Chat commands:\n\
         /help            Show this help\n\
         /reset           Clear conversation history and KV/recurrent cache\n\
         /system <TEXT>   Set a new system prompt and reset conversation\n\
         /image <PATH>    Attach an image (PNG/JPEG/BMP/PPM) to the next turn\n\
         /think           Toggle Qwen thinking mode on/off\n\
         /stats           Show current context length and last turn speed\n\
         /quit, /exit     Exit chat"
    );
}

pub fn run_chat(model: &QwenModel, tok: &Tokenizer, opts: ChatOptions) -> Result<()> {
    let mut cache = model.new_cache(opts.kv_type, opts.ctx_size);
    let mut system_prompt = opts
        .system_prompt
        .unwrap_or_else(|| "You are Qwen, a helpful assistant.".to_string());
    let mut think_mode = opts.think;
    let mut pending_image = opts.initial_image;
    let mut turn_idx = 0usize;
    let mut last_prefill_tps = 0.0f64;
    let mut last_decode_tps = 0.0f64;

    let dim = if opts.no_color { "" } else { "\x1b[2;3m" };
    let cyan = if opts.no_color { "" } else { "\x1b[1;36m" };
    let green = if opts.no_color { "" } else { "\x1b[1;32m" };
    let reset = if opts.no_color { "" } else { "\x1b[0m" };

    eprintln!(
        "Loaded {} on {} (ctx={}, kv={:?}{}{})",
        model.config.arch.name(),
        model.backend.name(),
        opts.ctx_size,
        opts.kv_type,
        if model.vision.is_some() { ", vision" } else { "" },
        if opts.mtp_k > 0 && model.mtp.is_some() {
            format!(", mtp={}", opts.mtp_k)
        } else {
            String::new()
        }
    );
    eprintln!("Type your message and press Enter. Type /help for commands, /quit to exit.\n");

    let stdin = io::stdin();
    let mut stdin_lock = stdin.lock();
    let mut line = String::new();

    loop {
        print!("{cyan}you>{reset} ");
        let _ = io::stdout().flush();

        line.clear();
        let n = stdin_lock.read_line(&mut line)?;
        if n == 0 {
            println!();
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        if trimmed.starts_with('/') {
            let mut parts = trimmed.splitn(2, ' ');
            let cmd = parts.next().unwrap_or("");
            let arg = parts.next().unwrap_or("").trim();
            match cmd {
                "/quit" | "/exit" => break,
                "/help" => {
                    print_chat_help();
                    continue;
                }
                "/reset" | "/clear" => {
                    cache.reset();
                    turn_idx = 0;
                    pending_image = None;
                    println!("(conversation and KV cache cleared)");
                    continue;
                }
                "/system" => {
                    if arg.is_empty() {
                        println!("Current system prompt: {system_prompt}");
                    } else {
                        system_prompt = arg.to_string();
                        cache.reset();
                        turn_idx = 0;
                        println!("(system prompt updated and conversation reset)");
                    }
                    continue;
                }
                "/image" => {
                    if arg.is_empty() {
                        println!("Usage: /image <path/to/image.jpg>");
                    } else if model.vision.is_none() {
                        println!("(this model has no vision encoder; load one with --mmproj)");
                    } else {
                        let p = PathBuf::from(arg);
                        if !p.exists() {
                            println!("(file not found: {})", p.display());
                        } else {
                            pending_image = Some(p);
                            println!("(attached image '{arg}' for next turn)");
                        }
                    }
                    continue;
                }
                "/think" => {
                    think_mode = !think_mode;
                    println!("(thinking mode: {})", if think_mode { "ON" } else { "OFF" });
                    continue;
                }
                "/stats" => {
                    println!(
                        "Context: {}/{} tokens | last prefill: {:.1} tok/s | last decode: {:.1} tok/s",
                        cache.seq_len, cache.max_ctx_len, last_prefill_tps, last_decode_tps
                    );
                    continue;
                }
                other => {
                    println!("Unknown command '{other}'. Type /help for commands.");
                    continue;
                }
            }
        }

        // Build ChatML turn delta so existing KV/recurrent cache is reused seamlessly
        let mut delta_text = String::new();
        if turn_idx == 0 {
            delta_text.push_str("<|im_start|>system\n");
            delta_text.push_str(&system_prompt);
            delta_text.push_str("<|im_end|>\n");
        }
        delta_text.push_str("<|im_start|>user\n");

        let mut delta_ids = tok.encode(&delta_text, false);
        let mut mm_pixels: Option<Vec<f32>> = None;
        let mut mm_grid: Vec<[usize; 3]> = Vec::new();

        if let Some(img_path) = pending_image.take() {
            if let Some(vis) = &model.vision {
                match RgbImage::load_file(&img_path) {
                    Ok(img) => {
                        let (patches, thw) = preprocess_image_for_qwen(
                            &img.data,
                            img.width,
                            img.height,
                            &vis.config,
                            448,
                        );
                        let merge = vis.config.spatial_merge_size;
                        let n_img_toks = (thw[0] * thw[1] * thw[2]) / (merge * merge);
                        delta_ids.push(model.config.vision_start_token_id);
                        delta_ids.resize(delta_ids.len() + n_img_toks, model.config.image_token_id);
                        delta_ids.push(model.config.vision_end_token_id);
                        mm_pixels = Some(patches);
                        mm_grid.push(thw);
                    }
                    Err(e) => {
                        eprintln!("Failed to load image '{}': {e}", img_path.display());
                        continue;
                    }
                }
            }
        }

        let mut suffix_text = String::new();
        suffix_text.push_str(trimmed);
        suffix_text.push_str("<|im_end|>\n<|im_start|>assistant\n");
        let has_think = supports_think(tok);
        if has_think {
            if think_mode {
                suffix_text.push_str("<think>\n");
            } else {
                suffix_text.push_str("<think>\n\n</think>\n\n");
            }
        }
        delta_ids.extend_from_slice(&tok.encode(&suffix_text, false));

        print!("{green}qw3n>{reset} ");
        if think_mode && has_think {
            println!("{dim}<think>");
        }
        let _ = io::stdout().flush();

        let mut in_think = think_mode && has_think;
        let mut render_buf = String::new();
        let mut utf8 = Utf8Stream::new();
        let mut on_tok = |id: u32| {
            let piece = utf8.push_token(tok, id, false);
            if piece.is_empty() {
                return;
            }
            render_buf.push_str(&piece);
            if !in_think && render_buf.ends_with("<think>") {
                in_think = true;
                print!("{dim}{piece}");
            } else if in_think && render_buf.ends_with("</think>") {
                in_think = false;
                print!("{piece}{reset}");
            } else {
                print!("{piece}");
            }
            let _ = io::stdout().flush();
        };

        let gen_result = if let Some(pixels) = mm_pixels {
            // Prefill multimodal turn first, then continue decoding
            let _ = model.forward_multimodal(&delta_ids, Some(&pixels), &mm_grid, &mut cache, false)?;
            let last_tok = *delta_ids.last().unwrap_or(&0);
            generate(model, tok, &mut cache, &[last_tok], &opts.sampling, &mut on_tok)
                .map(|(ids, stats)| (ids, stats, None))
        } else if opts.mtp_k > 0 && model.mtp.is_some() && opts.sampling.temperature <= 0.0 {
            generate_with_mtp(
                model,
                tok,
                &mut cache,
                &delta_ids,
                opts.sampling.max_new_tokens,
                opts.mtp_k,
                &mut on_tok,
            )
            .map(|(ids, ms)| (ids, ms.gen, Some((ms.total_accepted, ms.total_drafted))))
        } else {
            generate(model, tok, &mut cache, &delta_ids, &opts.sampling, &mut on_tok)
                .map(|(ids, stats)| (ids, stats, None))
        };

        if in_think {
            print!("{reset}");
        }
        println!();

        match gen_result {
            Ok((_gen_ids, stats, mtp_info)) => {
                last_prefill_tps = stats.prefill_tok_s();
                last_decode_tps = stats.decode_tok_s();
                if let Some((acc, drafted)) = mtp_info {
                    eprintln!(
                        "{dim}[{} tok | {:.1} tok/s | mtp accepted {acc}/{drafted} | ctx {}/{}]{reset}",
                        stats.generated_tokens,
                        stats.decode_tok_s(),
                        cache.seq_len,
                        cache.max_ctx_len
                    );
                } else {
                    eprintln!(
                        "{dim}[{} tok | prefill {:.1} tok/s | decode {:.1} tok/s | ctx {}/{}]{reset}",
                        stats.generated_tokens,
                        stats.prefill_tok_s(),
                        stats.decode_tok_s(),
                        cache.seq_len,
                        cache.max_ctx_len
                    );
                }
                // Feed closing `<|im_end|>\n` into the cache so the next turn starts cleanly
                let close_ids = tok.encode("<|im_end|>\n", false);
                if !close_ids.is_empty() && cache.seq_len + close_ids.len() <= cache.max_ctx_len {
                    let _ = model.forward(&close_ids, &mut cache, false);
                }
                turn_idx += 1;
            }
            Err(e) => {
                eprintln!("Generation error: {e}");
            }
        }
    }

    Ok(())
}

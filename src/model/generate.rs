use std::collections::HashMap;
use std::time::Instant;

use crate::error::Result;
use crate::model::cache::QwenCache;
use crate::model::QwenModel;
use crate::tokenizer::Tokenizer;

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub max_new_tokens: usize,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.0,
            repeat_penalty: 1.0,
            max_new_tokens: 128,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GenerateStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
}

impl GenerateStats {
    pub fn prefill_tok_s(&self) -> f64 {
        if self.prefill_ms > 0.0 {
            self.prompt_tokens as f64 / (self.prefill_ms / 1000.0)
        } else {
            0.0
        }
    }

    pub fn decode_tok_s(&self) -> f64 {
        if self.decode_ms > 0.0 {
            self.generated_tokens as f64 / (self.decode_ms / 1000.0)
        } else {
            0.0
        }
    }
}

struct XorShift64Star(u64);

impl XorShift64Star {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

fn sample_logits(
    logits: &mut [f32],
    params: &SamplingParams,
    counts: &HashMap<u32, usize>,
    rng: &mut XorShift64Star,
) -> u32 {
    if params.repeat_penalty > 1.0 && !counts.is_empty() {
        for (&tok, _) in counts {
            if let Some(l) = logits.get_mut(tok as usize) {
                if *l > 0.0 {
                    *l /= params.repeat_penalty;
                } else {
                    *l *= params.repeat_penalty;
                }
            }
        }
    }

    if params.temperature <= 0.0 {
        let mut best_i = 0u32;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i as u32;
            }
        }
        return best_i;
    }

    let inv_t = 1.0 / params.temperature;
    let mut pairs: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as u32, v * inv_t))
        .collect();

    // O(V) top-k selection using introselect before sorting
    let k = if params.top_k > 0 && params.top_k < pairs.len() {
        params.top_k
    } else {
        pairs.len()
    };
    if k < pairs.len() {
        pairs.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        pairs.truncate(k);
    }
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));

    let max_l = pairs[0].1;
    let mut probs: Vec<(u32, f32)> = Vec::with_capacity(pairs.len());
    let mut sum_p = 0.0f32;
    for &(id, l) in &pairs {
        let p = (l - max_l).exp();
        probs.push((id, p));
        sum_p += p;
    }
    let inv_s = if sum_p > 0.0 { 1.0 / sum_p } else { 1.0 };
    for p in &mut probs {
        p.1 *= inv_s;
    }

    if params.min_p > 0.0 {
        let thresh = probs[0].1 * params.min_p;
        probs.retain(|p| p.1 >= thresh);
    }
    if params.top_p < 1.0 && probs.len() > 1 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &probs {
            cum += p;
            keep += 1;
            if cum >= params.top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
    }

    let total: f32 = probs.iter().map(|p| p.1).sum();
    let r = rng.next_f32() * total;
    let mut acc = 0.0f32;
    for &(id, p) in &probs {
        acc += p;
        if r <= acc {
            return id;
        }
    }
    probs.last().map(|p| p.0).unwrap_or(0)
}

/// Generate up to `params.max_new_tokens` tokens from `prompt_ids`, invoking `on_token` for each.
pub fn generate(
    model: &QwenModel,
    tokenizer: &Tokenizer,
    cache: &mut QwenCache,
    prompt_ids: &[u32],
    params: &SamplingParams,
    mut on_token: impl FnMut(u32),
) -> Result<(Vec<u32>, GenerateStats)> {
    let greedy_fast = params.temperature <= 0.0 && params.repeat_penalty <= 1.0;
    let mut rng = XorShift64Star::new(params.seed);
    let mut counts: HashMap<u32, usize> = HashMap::new();
    for &id in prompt_ids {
        *counts.entry(id).or_insert(0) += 1;
    }

    let t0 = Instant::now();
    let mut next_tok = if greedy_fast {
        model.forward_greedy(prompt_ids, cache)?
    } else {
        let mut logits = model.forward(prompt_ids, cache, false)?;
        sample_logits(&mut logits, params, &counts, &mut rng)
    };
    let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut generated = Vec::new();
    let t1 = Instant::now();
    for _ in 0..params.max_new_tokens {
        if tokenizer.is_eos(next_tok) {
            break;
        }
        generated.push(next_tok);
        *counts.entry(next_tok).or_insert(0) += 1;
        on_token(next_tok);

        if generated.len() >= params.max_new_tokens {
            break;
        }
        next_tok = if greedy_fast {
            model.forward_greedy(&[next_tok], cache)?
        } else {
            let mut logits = model.forward(&[next_tok], cache, false)?;
            sample_logits(&mut logits, params, &counts, &mut rng)
        };
    }
    let decode_ms = t1.elapsed().as_secs_f64() * 1000.0;

    Ok((
        generated.clone(),
        GenerateStats {
            prompt_tokens: prompt_ids.len(),
            generated_tokens: generated.len(),
            prefill_ms,
            decode_ms,
        },
    ))
}

#[derive(Debug, Clone)]
pub struct MtpStats {
    pub gen: GenerateStats,
    pub total_drafted: usize,
    pub total_accepted: usize,
}

fn argmax_slice(s: &[f32]) -> u32 {
    let mut best_i = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in s.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i as u32;
        }
    }
    best_i
}

/// Lossless greedy speculative decoding using the model's `mtp` drafter (`K+1` single-pass
/// verification). Output token sequence is bit-identical to standard greedy decoding!
pub fn generate_with_mtp(
    model: &QwenModel,
    tokenizer: &Tokenizer,
    cache: &mut QwenCache,
    prompt_ids: &[u32],
    max_new_tokens: usize,
    draft_k: usize,
    mut on_token: impl FnMut(u32),
) -> Result<(Vec<u32>, MtpStats)> {
    let mut mtp_cache = crate::model::mtp::MtpCache::new(model, cache.kv_type);
    let vocab = model.config.vocab_size;
    let h_dim = if model.config.has_hyper_connections() {
        model.config.hc_count * model.config.hidden_size
    } else {
        model.config.hidden_size
    };
    let k_draft = draft_k.max(1);

    let t0 = Instant::now();
    let (prefill_logits, prefill_hidden) = model.forward_with_hidden(prompt_ids, cache)?;
    let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut cur_tok = argmax_slice(&prefill_logits[(prompt_ids.len() - 1) * vocab..]);
    let mut cur_hidden = prefill_hidden[(prompt_ids.len() - 1) * h_dim..].to_vec();

    let mut generated = Vec::new();
    let mut total_drafted = 0usize;
    let mut total_accepted = 0usize;

    let t1 = Instant::now();
    while generated.len() < max_new_tokens {
        if tokenizer.is_eos(cur_tok) {
            break;
        }
        generated.push(cur_tok);
        on_token(cur_tok);
        if generated.len() >= max_new_tokens {
            break;
        }

        let rem = max_new_tokens - generated.len();
        let step_k = k_draft.min(rem);
        let base_pos = cache.seq_len;
        let mtp_base = mtp_cache.seq_len;

        // 1. Draft `step_k` speculative tokens
        let drafted = model.mtp_draft_k(cur_tok, &cur_hidden, &mut mtp_cache, base_pos, step_k)?;
        total_drafted += drafted.len();

        // 2. Snapshot state (needed for hybrid DeltaNet/PLE rollback) and run single K+1 verification
        let snap = model.snapshot_cache_for_rollback(cache)?;
        let mut verify_ids = Vec::with_capacity(1 + drafted.len());
        verify_ids.push(cur_tok);
        verify_ids.extend_from_slice(&drafted);

        let (v_logits, v_hidden) = model.forward_with_hidden(&verify_ids, cache)?;

        // 3. Accept longest matching prefix + 1 bonus/correction token from target model
        let mut accepted = 0usize;
        let mut bonus_tok = argmax_slice(&v_logits[0..vocab]);
        while accepted < drafted.len() && bonus_tok == drafted[accepted] {
            if tokenizer.is_eos(bonus_tok) {
                break;
            }
            generated.push(bonus_tok);
            on_token(bonus_tok);
            accepted += 1;
            if generated.len() >= max_new_tokens {
                break;
            }
            bonus_tok = argmax_slice(&v_logits[accepted * vocab..(accepted + 1) * vocab]);
        }
        total_accepted += accepted;

        // 4. Rollback target & MTP caches if any draft token was rejected
        let keep_new = accepted + 1; // `cur_tok` + `accepted` verified draft tokens
        if keep_new < verify_ids.len() {
            let has_recurrent = model.config.layer_types.iter().any(|&lt| {
                lt == crate::model::config::LayerType::LinearAttention
            }) || !model.config.ple_layer_ids.is_empty();
            if has_recurrent {
                // Exact state replay for recurrent DeltaNet / PLE layers
                model.restore_cache_snapshot(cache, snap)?;
                let replay_ids = &verify_ids[..keep_new];
                let (_, r_hidden) = model.forward_with_hidden(replay_ids, cache)?;
                cur_hidden = r_hidden[(keep_new - 1) * h_dim..keep_new * h_dim].to_vec();
            } else {
                cache.truncate_kv(base_pos + keep_new);
                cur_hidden = v_hidden[(keep_new - 1) * h_dim..keep_new * h_dim].to_vec();
            }
            mtp_cache.truncate_to(mtp_base + accepted);
        } else {
            cur_hidden = v_hidden[(keep_new - 1) * h_dim..keep_new * h_dim].to_vec();
        }
        cur_tok = bonus_tok;
    }
    let decode_ms = t1.elapsed().as_secs_f64() * 1000.0;

    Ok((
        generated.clone(),
        MtpStats {
            gen: GenerateStats {
                prompt_tokens: prompt_ids.len(),
                generated_tokens: generated.len(),
                prefill_ms,
                decode_ms,
            },
            total_drafted,
            total_accepted,
        },
    ))
}

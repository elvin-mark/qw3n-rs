use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::path::Path;

use crate::error::{Error, Result};
use crate::formats::gguf::GgufFile;
use crate::formats::json::JsonValue;

/// Pure-Rust HuggingFace `tokenizer.json` / GGUF tokenizer supporting GPT-2 byte-level BPE
/// (Qwen2.5, Qwen3, Qwen3.5, Qwen4) and SentencePiece Metaspace BPE with O(1) special-token
/// pre-filtering and O(N log N) zero-allocation ID-keyed heap BPE.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    id_to_token: Vec<String>,
    token_to_id: HashMap<String, u32>,
    special_tokens: Vec<(String, u32)>,
    special_first_byte: [bool; 256],
    special_ids: HashMap<u32, bool>,
    /// ID-keyed BPE merge table: `(left_id, right_id) -> (rank, merged_id)`.
    merges: HashMap<(u32, u32), (usize, u32)>,
    use_byte_level: bool,
    use_metaspace: bool,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: u32,
}

fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);

    let mut present = [false; 256];
    for &b in &bs {
        present[b as usize] = true;
    }

    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    for &b in &bs {
        let ch = char::from_u32(b as u32).unwrap();
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b);
    }
    let mut n = 0u32;
    for b in 0u16..=255 {
        let bu = b as u8;
        if !present[bu as usize] {
            let ch = char::from_u32(256 + n).unwrap();
            byte_to_char[bu as usize] = ch;
            char_to_byte.insert(ch, bu);
            n += 1;
        }
    }
    (byte_to_char, char_to_byte)
}

fn build_special_first_byte(special_tokens: &[(String, u32)]) -> [bool; 256] {
    let mut table = [false; 256];
    for (tok, _) in special_tokens {
        if let Some(&b) = tok.as_bytes().first() {
            table[b as usize] = true;
        }
    }
    table
}

fn insert_bpe_merge(
    merges: &mut HashMap<(u32, u32), (usize, u32)>,
    token_to_id: &HashMap<String, u32>,
    a: &str,
    b: &str,
    rank: usize,
) {
    if let (Some(&id_a), Some(&id_b)) = (token_to_id.get(a), token_to_id.get(b)) {
        let mut combined = String::with_capacity(a.len() + b.len());
        combined.push_str(a);
        combined.push_str(b);
        if let Some(&id_ab) = token_to_id.get(&combined) {
            merges.entry((id_a, id_b)).or_insert((rank, id_ab));
        }
    }
}

impl Tokenizer {
    pub fn from_dir(
        dir: &Path,
        bos_id: Option<u32>,
        eos_ids: Vec<u32>,
        pad_id: u32,
    ) -> Result<Self> {
        let path = dir.join("tokenizer.json");
        if !path.exists() {
            return Err(Error::Tokenizer(format!(
                "tokenizer.json not found in {}",
                dir.display()
            )));
        }
        let text = std::fs::read_to_string(&path)?;
        Self::from_json_str(&text, bos_id, eos_ids, pad_id)
    }

    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let tokens_arr = gguf
            .get_meta("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .ok_or_else(|| Error::Tokenizer("missing tokenizer.ggml.tokens in GGUF".into()))?;
        let types_arr = gguf
            .get_meta("tokenizer.ggml.token_type")
            .and_then(|v| v.as_array());

        let mut id_to_token = Vec::with_capacity(tokens_arr.len());
        let mut token_to_id = HashMap::with_capacity(tokens_arr.len());
        let mut special_tokens = Vec::new();
        let mut special_ids = HashMap::new();

        for (idx, val) in tokens_arr.iter().enumerate() {
            let tok = val.as_str().unwrap_or("").to_string();
            let id = idx as u32;
            token_to_id.insert(tok.clone(), id);
            let is_ctrl = types_arr
                .and_then(|a| a.get(idx))
                .and_then(|v| v.as_usize())
                .map(|t| t == 3 || t == 4)
                .unwrap_or(false);
            if is_ctrl && !tok.is_empty() {
                special_tokens.push((tok.clone(), id));
                special_ids.insert(id, true);
            }
            id_to_token.push(tok);
        }
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
        let special_first_byte = build_special_first_byte(&special_tokens);

        let mut merges = HashMap::new();
        if let Some(m_arr) = gguf
            .get_meta("tokenizer.ggml.merges")
            .and_then(|v| v.as_array())
        {
            merges.reserve(m_arr.len());
            for (rank, entry) in m_arr.iter().enumerate() {
                if let Some(s) = entry.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        insert_bpe_merge(&mut merges, &token_to_id, a, b, rank);
                    }
                }
            }
        }

        let bos_token_id = gguf
            .get_meta("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_usize())
            .map(|v| v as u32);
        let eos_token_id = gguf
            .get_meta("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_usize())
            .unwrap_or(151645) as u32;
        let pad_token_id = gguf
            .get_meta("tokenizer.ggml.padding_token_id")
            .and_then(|v| v.as_usize())
            .unwrap_or(eos_token_id as usize) as u32;

        let model_kind = gguf
            .get_meta("tokenizer.ggml.model")
            .and_then(|v| v.as_str())
            .unwrap_or("gpt2");
        let use_byte_level = model_kind == "gpt2" || token_to_id.contains_key("Ġ");
        let use_metaspace = !use_byte_level && token_to_id.contains_key("▁");
        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();

        let mut eos_token_ids = vec![eos_token_id];
        for tok in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(&id) = token_to_id.get(tok) {
                if !eos_token_ids.contains(&id) {
                    eos_token_ids.push(id);
                }
            }
        }

        Ok(Self {
            id_to_token,
            token_to_id,
            special_tokens,
            special_first_byte,
            special_ids,
            merges,
            use_byte_level,
            use_metaspace,
            byte_to_char,
            char_to_byte,
            bos_token_id,
            eos_token_ids,
            pad_token_id,
        })
    }

    pub fn from_json_str(
        text: &str,
        bos_id: Option<u32>,
        eos_ids: Vec<u32>,
        pad_id: u32,
    ) -> Result<Self> {
        let root = JsonValue::parse(text)?;
        let model = root
            .get("model")
            .ok_or_else(|| Error::Tokenizer("missing 'model' in tokenizer.json".into()))?;

        let vocab_obj = model
            .get("vocab")
            .and_then(|v| v.as_object())
            .ok_or_else(|| Error::Tokenizer("missing 'model.vocab' in tokenizer.json".into()))?;

        let mut max_id = 0usize;
        for (_, v) in vocab_obj {
            if let Some(id) = v.as_usize() {
                max_id = max_id.max(id);
            }
        }
        if let Some(added) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for item in added {
                if let Some(id) = item.get("id").and_then(|v| v.as_usize()) {
                    max_id = max_id.max(id);
                }
            }
        }

        let mut id_to_token = vec![String::new(); max_id + 1];
        let mut token_to_id = HashMap::with_capacity(vocab_obj.len());
        for (tok, v) in vocab_obj {
            if let Some(id) = v.as_usize() {
                id_to_token[id] = tok.clone();
                token_to_id.insert(tok.clone(), id as u32);
            }
        }

        let mut special_tokens = Vec::new();
        let mut special_ids = HashMap::new();
        if let Some(added) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for item in added {
                if let (Some(id), Some(content)) = (
                    item.get("id").and_then(|v| v.as_usize()),
                    item.get("content").and_then(|v| v.as_str()),
                ) {
                    if id < id_to_token.len() {
                        id_to_token[id] = content.to_string();
                    }
                    token_to_id.insert(content.to_string(), id as u32);
                    let is_special = item
                        .get("special")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    if is_special && !content.is_empty() {
                        special_tokens.push((content.to_string(), id as u32));
                        special_ids.insert(id as u32, true);
                    }
                }
            }
        }
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
        let special_first_byte = build_special_first_byte(&special_tokens);

        let mut merges = HashMap::new();
        if let Some(m_arr) = model.get("merges").and_then(|v| v.as_array()) {
            merges.reserve(m_arr.len());
            for (rank, entry) in m_arr.iter().enumerate() {
                if let Some(s) = entry.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        insert_bpe_merge(&mut merges, &token_to_id, a, b, rank);
                    }
                } else if let Some(pair) = entry.as_array() {
                    if pair.len() == 2 {
                        if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                            insert_bpe_merge(&mut merges, &token_to_id, a, b, rank);
                        }
                    }
                }
            }
        }

        let pre_tok_str = format!("{:?}", root.get("pre_tokenizer"));
        let use_byte_level =
            pre_tok_str.contains("ByteLevel") || token_to_id.contains_key("Ġ");
        let use_metaspace =
            !use_byte_level && (pre_tok_str.contains("Metaspace") || token_to_id.contains_key("▁"));
        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();

        Ok(Self {
            id_to_token,
            token_to_id,
            special_tokens,
            special_first_byte,
            special_ids,
            merges,
            use_byte_level,
            use_metaspace,
            byte_to_char,
            char_to_byte,
            bos_token_id: bos_id,
            eos_token_ids: eos_ids,
            pad_token_id: pad_id,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    pub fn is_eos(&self, id: u32) -> bool {
        self.eos_token_ids.contains(&id)
    }

    pub fn token_id(&self, tok: &str) -> Option<u32> {
        self.token_to_id.get(tok).copied()
    }

    /// Encode text into token IDs (does not prepend BOS unless `add_bos` is true).
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos {
            if let Some(bos) = self.bos_token_id {
                out.push(bos);
            }
        }
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        let mut seg_start = 0usize;
        while pos < bytes.len() {
            if self.special_first_byte[bytes[pos] as usize] {
                let rest = &text[pos..];
                if let Some((tok, id)) = self
                    .special_tokens
                    .iter()
                    .find(|(t, _)| rest.starts_with(t.as_str()))
                {
                    if pos > seg_start {
                        self.encode_segment(&text[seg_start..pos], &mut out);
                    }
                    out.push(*id);
                    pos += tok.len();
                    seg_start = pos;
                    continue;
                }
            }
            let ch_len = text[pos..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
            pos += ch_len;
        }
        if seg_start < text.len() {
            self.encode_segment(&text[seg_start..], &mut out);
        }
        out
    }

    fn encode_segment(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let mut initial_ids: Vec<u32> = Vec::with_capacity(text.len());
        if self.use_byte_level {
            for &b in text.as_bytes() {
                let ch = self.byte_to_char[b as usize];
                let mut buf = [0u8; 4];
                let s = ch.encode_utf8(&mut buf);
                if let Some(&id) = self.token_to_id.get(s) {
                    initial_ids.push(id);
                }
            }
        } else {
            let mut mapped = String::with_capacity(text.len() + 4);
            if self.use_metaspace {
                for ch in text.chars() {
                    if ch == ' ' {
                        mapped.push('▁');
                    } else {
                        mapped.push(ch);
                    }
                }
            } else {
                mapped.push_str(text);
            }
            for ch in mapped.chars() {
                let mut buf = [0u8; 4];
                let s = ch.encode_utf8(&mut buf);
                if let Some(&id) = self.token_to_id.get(s) {
                    initial_ids.push(id);
                } else {
                    for &b in s.as_bytes() {
                        let hex = format!("<0x{b:02X}>");
                        if let Some(&id) = self.token_to_id.get(&hex) {
                            initial_ids.push(id);
                        }
                    }
                }
            }
        }

        if initial_ids.len() <= 1 || self.merges.is_empty() {
            out.extend_from_slice(&initial_ids);
            return;
        }

        // O(N log N) zero-alloc BPE using flat arena doubly-linked list + min-heap.
        struct Node {
            id: u32,
            prev: isize,
            next: isize,
            alive: bool,
        }
        let n = initial_ids.len();
        let mut nodes: Vec<Node> = initial_ids
            .into_iter()
            .enumerate()
            .map(|(i, id)| Node {
                id,
                prev: i as isize - 1,
                next: if i + 1 < n { (i + 1) as isize } else { -1 },
                alive: true,
            })
            .collect();

        let mut heap: BinaryHeap<Reverse<(usize, usize, usize)>> = BinaryHeap::new();
        for i in 0..n - 1 {
            if let Some(&(rank, _)) = self.merges.get(&(nodes[i].id, nodes[i + 1].id)) {
                heap.push(Reverse((rank, i, i + 1)));
            }
        }

        while let Some(Reverse((_, l, r))) = heap.pop() {
            if !nodes[l].alive || !nodes[r].alive || nodes[l].next != r as isize {
                continue;
            }
            let Some(&(_, merged_id)) = self.merges.get(&(nodes[l].id, nodes[r].id)) else {
                continue;
            };
            nodes[l].id = merged_id;
            nodes[r].alive = false;
            let nr = nodes[r].next;
            nodes[l].next = nr;
            if nr >= 0 {
                nodes[nr as usize].prev = l as isize;
            }
            if nodes[l].prev >= 0 {
                let pl = nodes[l].prev as usize;
                if let Some(&(rank, _)) = self.merges.get(&(nodes[pl].id, nodes[l].id)) {
                    heap.push(Reverse((rank, pl, l)));
                }
            }
            if nr >= 0 {
                let nru = nr as usize;
                if let Some(&(rank, _)) = self.merges.get(&(nodes[l].id, nodes[nru].id)) {
                    heap.push(Reverse((rank, l, nru)));
                }
            }
        }

        let mut cur = 0isize;
        while cur >= 0 {
            let u = cur as usize;
            if nodes[u].alive {
                out.push(nodes[u].id);
            }
            cur = nodes[u].next;
        }
    }

    /// Decode a sequence of token IDs into raw bytes (preserving split multi-byte UTF-8 sequences).
    pub fn decode_bytes(&self, ids: &[u32], skip_special: bool) -> Vec<u8> {
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            if skip_special && self.special_ids.contains_key(&id) {
                continue;
            }
            let Some(tok) = self.id_to_token.get(id as usize) else {
                continue;
            };
            if self.special_ids.contains_key(&id) {
                bytes.extend_from_slice(tok.as_bytes());
                continue;
            }
            if self.use_byte_level {
                for ch in tok.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        bytes.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            } else if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                    bytes.push(b);
                }
            } else if self.use_metaspace {
                for ch in tok.chars() {
                    if ch == '▁' {
                        bytes.push(b' ');
                    } else {
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            } else {
                bytes.extend_from_slice(tok.as_bytes());
            }
        }
        bytes
    }

    /// Decode a sequence of token IDs back into UTF-8 text.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let bytes = self.decode_bytes(ids, skip_special);
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Incremental UTF-8 byte buffer so multi-byte characters / emojis split across BPE tokens
/// render cleanly without emitting U+FFFD replacement characters.
#[derive(Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    pub fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    pub fn push_token(&mut self, tok: &Tokenizer, id: u32, skip_special: bool) -> String {
        let chunk = tok.decode_bytes(&[id], skip_special);
        self.pending.extend_from_slice(&chunk);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        out.push_str(&String::from_utf8_lossy(&self.pending[..valid]));
                        self.pending.drain(..valid);
                    }
                    if let Some(err_len) = e.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..err_len);
                    } else {
                        // Incomplete trailing UTF-8 sequence — wait for next token.
                        break;
                    }
                }
            }
        }
        out
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

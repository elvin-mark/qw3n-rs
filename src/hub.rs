//! HuggingFace model cache & `qw3n pull` subcommand (zero-dependency via `curl`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::error::{Error, Result};
use crate::formats::gguf::parse_split_gguf_name;
use crate::formats::json::JsonValue;

/// Built-in short model alias mapping to a curated HuggingFace GGUF repo.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelAlias {
    pub name: &'static str,
    pub aliases: &'static [&'static str],
    pub repo: &'static str,
    pub default_quant: &'static str,
    pub description: &'static str,
}

/// Curated built-in model aliases spanning Qwen2.5 through Qwen4-35B-A3B.
pub const MODEL_ALIASES: &[ModelAlias] = &[
    ModelAlias {
        name: "qwen2.5-0.5b",
        aliases: &["2.5-0.5b", "qwen2.5-0.5b-it"],
        repo: "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        default_quant: "Q4_K_M",
        description: "Qwen2.5 0.5B Instruct (Q4_K_M)",
    },
    ModelAlias {
        name: "qwen2.5-3b",
        aliases: &["2.5-3b", "qwen2.5-3b-it"],
        repo: "Qwen/Qwen2.5-3B-Instruct-GGUF",
        default_quant: "Q4_K_M",
        description: "Qwen2.5 3B Instruct (Q4_K_M)",
    },
    ModelAlias {
        name: "qwen2.5-7b",
        aliases: &["2.5-7b", "qwen2.5", "qwen2.5-7b-it"],
        repo: "Qwen/Qwen2.5-7B-Instruct-GGUF",
        default_quant: "Q4_K_M",
        description: "Qwen2.5 7B Instruct (Q4_K_M)",
    },
    ModelAlias {
        name: "qwen3-0.6b",
        aliases: &["3-0.6b"],
        repo: "Qwen/Qwen3-0.6B-GGUF",
        default_quant: "Q8_0",
        description: "Qwen3 0.6B (Q8_0)",
    },
    ModelAlias {
        name: "qwen3-4b",
        aliases: &["3-4b"],
        repo: "Qwen/Qwen3-4B-GGUF",
        default_quant: "Q4_K_M",
        description: "Qwen3 4B (Q4_K_M)",
    },
    ModelAlias {
        name: "qwen3-8b",
        aliases: &["3-8b", "qwen3"],
        repo: "Qwen/Qwen3-8B-GGUF",
        default_quant: "Q4_K_M",
        description: "Qwen3 8B (Q4_K_M)",
    },
    ModelAlias {
        name: "qwen3-30b-a3b",
        aliases: &["30b-a3b", "3-30b-a3b", "qwen3-moe"],
        repo: "Qwen/Qwen3-30B-A3B-GGUF",
        default_quant: "Q4_K_M",
        description: "Qwen3 30B-A3B MoE (Q4_K_M)",
    },
    ModelAlias {
        name: "qwen3.5-9b",
        aliases: &["3.5-9b", "qwen3.5"],
        repo: "unsloth/Qwen3.5-9B-GGUF",
        default_quant: "Q4_K_M",
        description: "Qwen3.5 9B Hybrid Gated DeltaNet (Q4_K_M)",
    },
    ModelAlias {
        name: "qwen3.5-35b-a3b",
        aliases: &["35b-a3b", "3.5-35b-a3b", "qwen3.5-moe"],
        repo: "unsloth/Qwen3.5-35B-A3B-GGUF",
        default_quant: "Q4_K_M",
        description: "Qwen3.5 35B-A3B Hybrid DeltaNet MoE (Q4_K_M)",
    },
    ModelAlias {
        name: "qwen4-35b-a3b",
        aliases: &["4-35b-a3b", "qwen4", "qwen4-moe"],
        repo: "unsloth/Qwen4-35B-A3B-GGUF",
        default_quant: "Q4_K_M",
        description: "Qwen4 35B-A3B Hybrid DeltaNet + HC + QSA MoE (Q4_K_M)",
    },
];

/// Look up a built-in short alias (case-insensitive).
pub fn lookup_alias(name: &str) -> Option<&'static ModelAlias> {
    MODEL_ALIASES.iter().find(|entry| {
        entry.name.eq_ignore_ascii_case(name)
            || entry.aliases.iter().any(|a| a.eq_ignore_ascii_case(name))
    })
}

/// Parsed HuggingFace or direct URL model specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelSpec {
    Hf {
        repo: String,
        filter: Option<String>,
    },
    Url {
        url: String,
        filename: String,
    },
}

/// Default cache directory (`$QW3N_CACHE_DIR`, `$XDG_CACHE_HOME/qw3n/models`, or `~/.cache/qw3n/models`).
pub fn cache_dir() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("QW3N_CACHE_DIR").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(dir));
    }
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(xdg).join("qw3n").join("models"));
    }
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(home)
            .join(".cache")
            .join("qw3n")
            .join("models"));
    }
    Err(Error::Config(
        "could not determine cache directory (set QW3N_CACHE_DIR or HOME)".into(),
    ))
}

/// Parse a remote model spec string (`<alias>[:quant]`, `hf://org/repo[:quant]`, `org/repo[:quant]`, or `https://...`).
/// Returns `None` for local filesystem paths and unknown single-word names.
pub fn parse_model_spec(raw: &str) -> Option<ModelSpec> {
    parse_model_spec_inner(raw, true)
}

/// Parse a remote `mmproj` spec string (`<alias>[:quant]`, `hf://org/repo[:quant]`, `org/repo[:quant]`, or `https://...`).
/// Unlike [`parse_model_spec`], a bare alias does not inherit its main-model default quant (e.g. `Q4_0`),
/// so companion projectors default to the best available precision (`BF16`, `F16`, `F32`, `Q8_0`).
pub fn parse_mmproj_spec(raw: &str) -> Option<ModelSpec> {
    parse_model_spec_inner(raw, false)
}

fn parse_model_spec_inner(raw: &str, use_alias_default_quant: bool) -> Option<ModelSpec> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }

    if s.starts_with("https://") || s.starts_with("http://") {
        let no_query = s.split('?').next().unwrap_or(s);
        let filename = no_query
            .rsplit('/')
            .next()
            .filter(|n| !n.is_empty())
            .unwrap_or("model.gguf")
            .to_string();
        return Some(ModelSpec::Url {
            url: s.to_string(),
            filename,
        });
    }

    let is_hf_scheme = s.starts_with("hf://");
    let body = s.strip_prefix("hf://").unwrap_or(s);

    // Local relative/absolute paths are never treated as HF repo IDs unless prefixed with hf://.
    if !is_hf_scheme && (s.starts_with('/') || s.starts_with("./") || s.starts_with("../")) {
        return None;
    }

    // Split optional `:quant` suffix.
    let (path_part, colon_filter) = match body.split_once(':') {
        Some((lhs, rhs)) => (lhs, Some(rhs.trim()).filter(|f| !f.is_empty())),
        None => (body, None),
    };

    let parts: Vec<&str> = path_part.split('/').filter(|p| !p.is_empty()).collect();
    if parts.len() == 1 && !is_hf_scheme {
        if let Some(alias) = lookup_alias(parts[0]) {
            let filter = colon_filter
                .or(use_alias_default_quant.then_some(alias.default_quant))
                .map(|f| f.to_string());
            return Some(ModelSpec::Hf {
                repo: alias.repo.to_string(),
                filter,
            });
        }
    }
    if parts.len() == 2 {
        return Some(ModelSpec::Hf {
            repo: format!("{}/{}", parts[0], parts[1]),
            filter: colon_filter.map(|f| f.to_string()),
        });
    }
    if parts.len() >= 3 {
        let repo = format!("{}/{}", parts[0], parts[1]);
        let file = parts[2..].join("/");
        return Some(ModelSpec::Hf {
            repo,
            filter: Some(file),
        });
    }

    None
}

fn ensure_curl() -> Result<()> {
    let ok = Command::new("curl")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !ok {
        return Err(Error::InvalidArg(
            "'curl' is required to download remote models. Install curl and retry.".into(),
        ));
    }
    Ok(())
}

fn curl_fetch_text(url: &str, hf_auth: bool) -> Result<String> {
    ensure_curl()?;
    let mut cmd = Command::new("curl");
    cmd.args(["--proto", "=https", "--tlsv1.2", "-fsSL"]);
    if hf_auth {
        if let Ok(tok) = std::env::var("HF_TOKEN") {
            let tok = tok.trim();
            if !tok.is_empty() {
                cmd.args(["-H", &format!("Authorization: Bearer {tok}")]);
            }
        }
    }
    cmd.arg(url);
    let out = cmd.output()?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(Error::Config(format!(
            "request to {url} failed: {}",
            stderr.trim()
        )));
    }
    String::from_utf8(out.stdout)
        .map_err(|e| Error::Config(format!("invalid UTF-8 response from {url}: {e}")))
}

fn curl_download_file(url: &str, dest: &Path, hf_auth: bool, force: bool) -> Result<()> {
    ensure_curl()?;
    if !force && dest.is_file() {
        eprintln!("Using cached {}", dest.display());
        return Ok(());
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }

    let part_path = dest.with_file_name(format!(
        "{}.part",
        dest.file_name().unwrap_or_default().to_string_lossy()
    ));

    let mut cmd = Command::new("curl");
    cmd.args([
        "--proto",
        "=https",
        "--tlsv1.2",
        "-fL",
        "--progress-bar",
        "-o",
        part_path
            .to_str()
            .ok_or_else(|| Error::InvalidArg("non-UTF-8 destination path".into()))?,
    ]);
    if !force && part_path.is_file() {
        // Resume interrupted downloads automatically.
        cmd.args(["-C", "-"]);
    }
    if hf_auth {
        if let Ok(tok) = std::env::var("HF_TOKEN") {
            let tok = tok.trim();
            if !tok.is_empty() {
                cmd.args(["-H", &format!("Authorization: Bearer {tok}")]);
            }
        }
    }
    cmd.arg(url);

    eprintln!("Downloading {url}");
    let status = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()?;
    if !status.success() {
        return Err(Error::Config(format!(
            "download failed for {url} (partial file kept at {} for resume)",
            part_path.display()
        )));
    }

    fs::rename(&part_path, dest)?;
    Ok(())
}

fn list_repo_ggufs(repo: &str) -> Result<Vec<String>> {
    let url = format!("https://huggingface.co/api/models/{repo}");
    let body = curl_fetch_text(&url, true)?;
    let json = JsonValue::parse(&body)?;
    let siblings = json
        .get("siblings")
        .and_then(|v| v.as_array())
        .ok_or_else(|| {
            Error::Config(format!("unexpected HuggingFace API response for '{repo}'"))
        })?;

    let mut files = Vec::new();
    for entry in siblings {
        if let Some(name) = entry.get("rfilename").and_then(|v| v.as_str()) {
            if name.to_ascii_lowercase().ends_with(".gguf") {
                files.push(name.to_string());
            }
        }
    }
    files.sort();
    Ok(files)
}

fn is_mmproj_file(name: &str) -> bool {
    name.to_ascii_lowercase().contains("mmproj")
}

fn is_auxiliary_gguf(name: &str) -> bool {
    let base = Path::new(name)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(name)
        .to_ascii_lowercase();
    base.contains("mmproj") || base.starts_with("mtp-") || base.starts_with("dflash-")
}

/// Choose the best main `.gguf` file from a list of repo files.
pub fn select_main_gguf<'a>(files: &'a [String], filter: Option<&str>) -> Option<&'a str> {
    let candidates: Vec<&str> = files
        .iter()
        .map(|s| s.as_str())
        .filter(|n| !is_auxiliary_gguf(n))
        .collect();

    if let Some(f) = filter {
        // Exact match first (case-insensitive).
        if let Some(&exact) = candidates.iter().find(|n| n.eq_ignore_ascii_case(f)) {
            return Some(exact);
        }
        // Substring match (e.g. "Q4_K_M", "Q4_0").
        let f_low = f.to_ascii_lowercase();
        if let Some(&matched) = candidates
            .iter()
            .find(|n| n.to_ascii_lowercase().contains(&f_low))
        {
            return Some(matched);
        }
        return None;
    }

    // Default quantization preference order.
    for pref in ["q4_k_m", "q4_0", "q4_k_s", "q5_k_m", "q8_0"] {
        if let Some(&found) = candidates
            .iter()
            .find(|n| n.to_ascii_lowercase().contains(pref))
        {
            return Some(found);
        }
    }

    candidates.first().copied()
}

/// Choose a companion `mmproj` file if the repo provides one.
pub fn select_mmproj_gguf(files: &[String]) -> Option<&str> {
    select_mmproj_gguf_filtered(files, None)
}

/// Choose a companion `mmproj` file, optionally filtered by exact name or substring (e.g. `Q8_0`).
pub fn select_mmproj_gguf_filtered<'a>(
    files: &'a [String],
    filter: Option<&str>,
) -> Option<&'a str> {
    let candidates: Vec<&str> = files
        .iter()
        .map(|s| s.as_str())
        .filter(|n| is_mmproj_file(n))
        .collect();

    if let Some(f) = filter {
        if let Some(&exact) = candidates.iter().find(|n| n.eq_ignore_ascii_case(f)) {
            return Some(exact);
        }
        let f_low = f.to_ascii_lowercase();
        if let Some(&matched) = candidates
            .iter()
            .find(|n| n.to_ascii_lowercase().contains(&f_low))
        {
            return Some(matched);
        }
        return None;
    }

    for pref in ["bf16", "f16", "f32", "q8_0"] {
        if let Some(&found) = candidates
            .iter()
            .find(|n| n.to_ascii_lowercase().contains(pref))
        {
            return Some(found);
        }
    }

    candidates.first().copied()
}

fn repo_cache_subdir(repo: &str) -> Result<PathBuf> {
    Ok(cache_dir()?.join(repo.replace('/', "__")))
}

/// Expand a selected main `.gguf` file into all of its split shards if it is part of a
/// multi-shard GGUF set (`*-00001-of-0000N.gguf`). Single-file GGUFs return a 1-element vec.
pub fn expand_split_gguf_files(main_file: &str, all_files: &[String]) -> Vec<String> {
    let Some((prefix, _idx, total)) = parse_split_gguf_name(main_file) else {
        return vec![main_file.to_string()];
    };
    let mut shards = Vec::with_capacity(total);
    for s in 1..=total {
        let expected = format!("{prefix}-{s:05}-of-{total:05}.gguf");
        if let Some(found) = all_files.iter().find(|f| f.eq_ignore_ascii_case(&expected)) {
            shards.push(found.clone());
        } else {
            shards.push(expected);
        }
    }
    shards
}

/// Find a locally cached main `.gguf` matching an HF spec without hitting the network.
/// For split GGUF models, requires all shards `1..=N` to be present locally.
fn find_cached_gguf(repo: &str, filter: Option<&str>) -> Option<PathBuf> {
    let dir = repo_cache_subdir(repo).ok()?;
    let entries = fs::read_dir(&dir).ok()?;
    let mut files = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("gguf"))
                .unwrap_or(false)
        {
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                files.push(name.to_string());
            }
        }
    }
    files.sort();
    let chosen = select_main_gguf(&files, filter)?;
    if let Some((prefix, _idx, total)) = parse_split_gguf_name(chosen) {
        for s in 1..=total {
            let shard_name = format!("{prefix}-{s:05}-of-{total:05}.gguf");
            if !dir.join(&shard_name).is_file() {
                return None;
            }
        }
        return Some(dir.join(format!("{prefix}-00001-of-{total:05}.gguf")));
    }
    Some(dir.join(chosen))
}

/// Pull a model spec into the local cache. Returns `(model_path, optional_mmproj_path)`.
pub fn pull_model_spec(
    spec: &ModelSpec,
    quant_override: Option<&str>,
    include_mmproj: bool,
    force: bool,
) -> Result<(PathBuf, Option<PathBuf>)> {
    match spec {
        ModelSpec::Url { url, filename } => {
            let dest = cache_dir()?.join("direct").join(filename);
            curl_download_file(url, &dest, url.contains("huggingface.co"), force)?;
            Ok((dest, None))
        }
        ModelSpec::Hf { repo, filter } => {
            let effective_filter = quant_override.or(filter.as_deref());
            if !force {
                if let Some(cached) = find_cached_gguf(repo, effective_filter) {
                    eprintln!("Using cached model {}", cached.display());
                    let cached_mmproj = if include_mmproj {
                        cached.parent().and_then(|dir| {
                            let names: Vec<String> = fs::read_dir(dir)
                                .ok()?
                                .flatten()
                                .filter_map(|e| e.file_name().into_string().ok())
                                .filter(|n| n.to_ascii_lowercase().ends_with(".gguf"))
                                .collect();
                            select_mmproj_gguf(&names).map(|n| dir.join(n))
                        })
                    } else {
                        None
                    };
                    return Ok((cached, cached_mmproj));
                }
            }

            eprintln!("Fetching file list from HuggingFace repo '{repo}'...");
            let files = list_repo_ggufs(repo)?;
            if files.is_empty() {
                return Err(Error::Config(format!(
                    "no .gguf files found in HuggingFace repo '{repo}'"
                )));
            }

            let main_file = select_main_gguf(&files, effective_filter).ok_or_else(|| {
                let avail = files.join(", ");
                Error::Config(format!(
                    "no .gguf file matching {:?} in '{repo}'. Available: {avail}",
                    effective_filter.unwrap_or("*")
                ))
            })?;

            let dir = repo_cache_subdir(repo)?;
            let shard_files = expand_split_gguf_files(main_file, &files);
            let mut main_dest = None;
            for (idx, shard_file) in shard_files.iter().enumerate() {
                let shard_url = format!("https://huggingface.co/{repo}/resolve/main/{shard_file}");
                let dest = dir.join(Path::new(shard_file).file_name().unwrap_or_default());
                curl_download_file(&shard_url, &dest, true, force)?;
                if idx == 0 {
                    main_dest = Some(dest);
                }
            }
            let main_dest = main_dest.unwrap();

            let mut mmproj_dest = None;
            if include_mmproj {
                if let Some(mm_file) = select_mmproj_gguf(&files) {
                    let mm_url = format!("https://huggingface.co/{repo}/resolve/main/{mm_file}");
                    let dest = dir.join(Path::new(mm_file).file_name().unwrap_or_default());
                    curl_download_file(&mm_url, &dest, true, force)?;
                    mmproj_dest = Some(dest);
                }
            }

            Ok((main_dest, mmproj_dest))
        }
    }
}

/// Resolve a `--model` path: returns it untouched if it exists locally,
/// otherwise downloads it if it looks like an alias, HF repo spec, or HTTPS URL.
pub fn resolve_model_path(raw: &Path) -> Result<PathBuf> {
    resolve_model_path_and_mmproj(raw, true).map(|(path, _)| path)
}

/// Resolve a `--model` path along with an optional companion `mmproj` path.
/// Local filesystem paths never trigger downloads or auto-attach a sibling `mmproj`.
pub fn resolve_model_path_and_mmproj(
    raw: &Path,
    include_mmproj: bool,
) -> Result<(PathBuf, Option<PathBuf>)> {
    if raw.exists() {
        return Ok((raw.to_path_buf(), None));
    }
    let s = raw.to_string_lossy();
    if let Some(spec) = parse_model_spec(&s) {
        return pull_model_spec(&spec, None, include_mmproj, false);
    }
    Ok((raw.to_path_buf(), None))
}

/// Resolve a `--mmproj` path: returns it untouched if it exists locally,
/// otherwise pulls/uses a cached `mmproj` matching an alias, HF repo spec, or HTTPS URL.
pub fn resolve_mmproj_path(raw: &Path) -> Result<PathBuf> {
    if raw.exists() {
        return Ok(raw.to_path_buf());
    }
    let s = raw.to_string_lossy();
    let Some(spec) = parse_mmproj_spec(&s) else {
        return Ok(raw.to_path_buf());
    };
    match spec {
        ModelSpec::Url { url, filename } => {
            let dest = cache_dir()?.join("direct").join(filename);
            curl_download_file(&url, &dest, url.contains("huggingface.co"), false)?;
            Ok(dest)
        }
        ModelSpec::Hf { repo, filter } => {
            if let Ok(dir) = repo_cache_subdir(&repo) {
                if let Ok(entries) = fs::read_dir(&dir) {
                    let mut names: Vec<String> = entries
                        .flatten()
                        .filter_map(|e| e.file_name().into_string().ok())
                        .filter(|n| n.to_ascii_lowercase().ends_with(".gguf"))
                        .collect();
                    names.sort();
                    if let Some(found) = select_mmproj_gguf_filtered(&names, filter.as_deref()) {
                        let cached = dir.join(found);
                        eprintln!("Using cached mmproj {}", cached.display());
                        return Ok(cached);
                    }
                }
            }

            eprintln!("Fetching file list from HuggingFace repo '{repo}'...");
            let files = list_repo_ggufs(&repo)?;
            let mm_file =
                select_mmproj_gguf_filtered(&files, filter.as_deref()).ok_or_else(|| {
                    let avail = files.join(", ");
                    Error::Config(format!(
                        "no mmproj .gguf file matching {:?} in '{repo}'. Available: {avail}",
                        filter.as_deref().unwrap_or("*")
                    ))
                })?;
            let dir = repo_cache_subdir(&repo)?;
            let mm_url = format!("https://huggingface.co/{repo}/resolve/main/{mm_file}");
            let dest = dir.join(Path::new(mm_file).file_name().unwrap_or_default());
            curl_download_file(&mm_url, &dest, true, false)?;
            Ok(dest)
        }
    }
}

pub fn cmd_pull(args: &[String]) -> Result<()> {
    let mut spec_str: Option<String> = None;
    let mut quant: Option<String> = None;
    let mut include_mmproj = true;
    let mut list_only = false;
    let mut force = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--quant" | "-q" => {
                i += 1;
                quant = Some(
                    args.get(i + 1)
                        .ok_or_else(|| Error::InvalidArg("missing value for --quant".into()))?
                        .clone(),
                );
            }
            "--mmproj" => include_mmproj = true,
            "--no-mmproj" => include_mmproj = false,
            "--list" => list_only = true,
            "--force" => force = true,
            "-h" | "--help" => {
                println!(
                    "USAGE:
  qw3n pull <SPEC> [OPTIONS]

BUILT-IN ALIASES:"
                );
                for alias in MODEL_ALIASES {
                    println!(
                        "  {:<18} -> {} ({})",
                        alias.name, alias.repo, alias.default_quant
                    );
                }
                println!(
                    "
SPEC FORMATS:
  <alias>[:QUANT]          Built-in alias (e.g. qwen2.5-7b, qwen3-8b, qwen3-30b-a3b, qwen3.5-35b-a3b, qwen4-35b-a3b)
  org/repo                 Download best GGUF (prefers Q4_K_M, Q4_0, Q8_0)
  org/repo:Q4_K_M          Filter GGUF filename by quantization substring
  org/repo/file.gguf       Download a specific GGUF file
  hf://org/repo[:QUANT]    Explicit HuggingFace URI
  https://.../model.gguf   Direct HTTPS download

OPTIONS:
  -q, --quant <QUANT>      Preferred quantization substring (e.g. Q4_K_M, Q4_0, Q8_0)
      --no-mmproj          Skip downloading companion mmproj GGUF if present
      --list               List .gguf files in the HuggingFace repo and exit
      --force              Re-download even if already cached

ENVIRONMENT:
  QW3N_CACHE_DIR           Override cache directory [default: ~/.cache/qw3n/models]
  HF_TOKEN                 Optional HuggingFace token for gated repositories"
                );
                return Ok(());
            }
            other if !other.starts_with('-') && spec_str.is_none() => {
                spec_str = Some(other.to_string());
            }
            other => {
                return Err(Error::InvalidArg(format!("unknown pull flag '{other}'")));
            }
        }
        i += 1;
    }

    let raw = spec_str.ok_or_else(|| {
        Error::InvalidArg(
            "missing model spec (e.g. 'qw3n pull qwen3-8b' or 'qw3n pull org/repo:Q4_K_M')".into(),
        )
    })?;
    let spec = parse_model_spec(&raw).ok_or_else(|| {
        let names = MODEL_ALIASES
            .iter()
            .map(|a| a.name)
            .collect::<Vec<_>>()
            .join(", ");
        Error::InvalidArg(format!(
            "invalid model spec '{raw}'. Expected an alias ({names}), org/repo[:quant], hf://org/repo, or https:// URL."
        ))
    })?;

    if list_only {
        match &spec {
            ModelSpec::Hf { repo, .. } => {
                let files = list_repo_ggufs(repo)?;
                if files.is_empty() {
                    println!("No .gguf files found in {repo}.");
                } else {
                    for f in files {
                        println!("{f}");
                    }
                }
                return Ok(());
            }
            ModelSpec::Url { .. } => {
                return Err(Error::InvalidArg(
                    "--list is only supported for HuggingFace repos".into(),
                ));
            }
        }
    }

    let (model_path, mmproj_path) =
        pull_model_spec(&spec, quant.as_deref(), include_mmproj, force)?;
    println!("Model cached at: {}", model_path.display());
    if let Some(ref mm) = mmproj_path {
        println!("MMProj cached at: {}", mm.display());
        println!(
            "\nRun with:\n  qw3n run --model {} --mmproj {} --prompt \"...\"",
            model_path.display(),
            mm.display()
        );
    } else {
        println!(
            "\nRun with:\n  qw3n run --model {} --prompt \"...\"",
            model_path.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_hf_specs() {
        assert_eq!(
            parse_model_spec("unsloth/gemma-4-E4B-it-GGUF"),
            Some(ModelSpec::Hf {
                repo: "unsloth/gemma-4-E4B-it-GGUF".into(),
                filter: None,
            })
        );
        assert_eq!(
            parse_model_spec("hf://unsloth/gemma-4-E4B-it-GGUF:Q4_K_M"),
            Some(ModelSpec::Hf {
                repo: "unsloth/gemma-4-E4B-it-GGUF".into(),
                filter: Some("Q4_K_M".into()),
            })
        );
        assert_eq!(
            parse_model_spec("unsloth/gemma-4-E4B-it-GGUF/gemma-4-E4B-it-Q4_0.gguf"),
            Some(ModelSpec::Hf {
                repo: "unsloth/gemma-4-E4B-it-GGUF".into(),
                filter: Some("gemma-4-E4B-it-Q4_0.gguf".into()),
            })
        );
    }

    #[test]
    fn parse_builtin_aliases() {
        assert_eq!(
            parse_model_spec("qwen2.5-7b"),
            Some(ModelSpec::Hf {
                repo: "Qwen/Qwen2.5-7B-Instruct-GGUF".into(),
                filter: Some("Q4_K_M".into()),
            })
        );
        assert_eq!(
            parse_model_spec("QWEN3-8B"),
            Some(ModelSpec::Hf {
                repo: "Qwen/Qwen3-8B-GGUF".into(),
                filter: Some("Q4_K_M".into()),
            })
        );
        assert_eq!(
            parse_model_spec("qwen3-8b:Q8_0"),
            Some(ModelSpec::Hf {
                repo: "Qwen/Qwen3-8B-GGUF".into(),
                filter: Some("Q8_0".into()),
            })
        );
        assert_eq!(
            parse_model_spec("30b-a3b"),
            Some(ModelSpec::Hf {
                repo: "Qwen/Qwen3-30B-A3B-GGUF".into(),
                filter: Some("Q4_K_M".into()),
            })
        );
        assert_eq!(
            parse_model_spec("qwen3.5-35b-a3b"),
            Some(ModelSpec::Hf {
                repo: "unsloth/Qwen3.5-35B-A3B-GGUF".into(),
                filter: Some("Q4_K_M".into()),
            })
        );
        assert_eq!(
            parse_model_spec("qwen4"),
            Some(ModelSpec::Hf {
                repo: "unsloth/Qwen4-35B-A3B-GGUF".into(),
                filter: Some("Q4_K_M".into()),
            })
        );
        assert_eq!(
            parse_model_spec("qwen4-35b-a3b:Q8_0"),
            Some(ModelSpec::Hf {
                repo: "unsloth/Qwen4-35B-A3B-GGUF".into(),
                filter: Some("Q8_0".into()),
            })
        );
        assert_eq!(parse_model_spec("./qwen3-8b"), None);
        assert_eq!(parse_model_spec("unknown-alias"), None);
    }

    #[test]
    fn parse_local_paths_return_none() {
        assert_eq!(parse_model_spec("./models/gemma.gguf"), None);
        assert_eq!(parse_model_spec("/abs/path/to/model"), None);
        assert_eq!(parse_model_spec("../model.gguf"), None);
        assert_eq!(parse_model_spec("model.gguf"), None);
    }

    #[test]
    fn select_prefers_q4_k_m_and_skips_mmproj() {
        let files = vec![
            "mmproj-BF16.gguf".to_string(),
            "model-Q8_0.gguf".to_string(),
            "model-Q4_K_M.gguf".to_string(),
            "model-Q4_0.gguf".to_string(),
        ];
        assert_eq!(select_main_gguf(&files, None), Some("model-Q4_K_M.gguf"));
        assert_eq!(
            select_main_gguf(&files, Some("Q4_0")),
            Some("model-Q4_0.gguf")
        );
        assert_eq!(select_mmproj_gguf(&files), Some("mmproj-BF16.gguf"));
    }

    #[test]
    fn parse_mmproj_aliases_ignore_default_quant() {
        assert_eq!(
            parse_mmproj_spec("qwen3.5-35b-a3b"),
            Some(ModelSpec::Hf {
                repo: "unsloth/Qwen3.5-35B-A3B-GGUF".into(),
                filter: None,
            })
        );
        assert_eq!(
            parse_mmproj_spec("qwen4:Q8_0"),
            Some(ModelSpec::Hf {
                repo: "unsloth/Qwen4-35B-A3B-GGUF".into(),
                filter: Some("Q8_0".into()),
            })
        );
    }

    #[test]
    fn select_mmproj_respects_filter() {
        let files = vec![
            "gemma-4-E4B-it-Q4_0.gguf".to_string(),
            "mmproj-gemma-4-E4B-it-BF16.gguf".to_string(),
            "mmproj-gemma-4-E4B-it-Q8_0.gguf".to_string(),
        ];
        assert_eq!(
            select_mmproj_gguf_filtered(&files, None),
            Some("mmproj-gemma-4-E4B-it-BF16.gguf")
        );
        assert_eq!(
            select_mmproj_gguf_filtered(&files, Some("Q8_0")),
            Some("mmproj-gemma-4-E4B-it-Q8_0.gguf")
        );
        assert_eq!(select_mmproj_gguf_filtered(&files, Some("Q4_0")), None);
    }

    #[test]
    fn select_skips_auxiliary_ggufs() {
        let files = vec![
            "dflash-gemma-4-26B-A4B-it-Q8_0.gguf".to_string(),
            "gemma-4-26B-A4B-it-Q4_0.gguf".to_string(),
            "gemma-4-26B-A4B-it-Q8_0.gguf".to_string(),
            "mmproj-gemma-4-26B-A4B-it-BF16.gguf".to_string(),
            "mtp-gemma-4-26B-A4B-it-Q4_0.gguf".to_string(),
        ];
        assert_eq!(
            select_main_gguf(&files, Some("Q4_0")),
            Some("gemma-4-26B-A4B-it-Q4_0.gguf")
        );
        assert_eq!(
            select_main_gguf(&files, Some("Q8_0")),
            Some("gemma-4-26B-A4B-it-Q8_0.gguf")
        );
    }

    #[test]
    fn expand_split_gguf_selects_all_shards() {
        let files = vec![
            "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf".to_string(),
            "qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf".to_string(),
            "qwen2.5-7b-instruct-q8_0-00001-of-00003.gguf".to_string(),
        ];
        let main = select_main_gguf(&files, Some("Q4_K_M")).unwrap();
        assert_eq!(main, "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf");
        assert_eq!(
            expand_split_gguf_files(main, &files),
            vec![
                "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf".to_string(),
                "qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf".to_string(),
            ]
        );
    }
}

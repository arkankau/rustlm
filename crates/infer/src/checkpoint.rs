//! loads a model folder. both kinds look like a hugging face gpt-2 folder:
//!
//! * `train`'s checkpoints: config.json (with `"tokenizer": "char"`), model.safetensors,
//!   and tokenizer.json holding the character vocabulary
//! * openai's gpt-2: config.json, model.safetensors, vocab.json and merges.txt
//!
//! gpt-2's folder can also hold a hugging face tokenizer.json, in a different format from
//! ours, so the tokenizer is chosen from config.json and never from which files exist

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use tensor::safetensors;

use crate::{
    config::Config,
    error::{read_json, read_to_string, LoadError},
    model::Gpt,
    tokenizer::{Bpe, CharTokenizer, Tokenizer},
};

pub const CONFIG_FILE: &str = "config.json";
pub const WEIGHTS_FILE: &str = "model.safetensors";
pub const CHAR_TOKENIZER_FILE: &str = "tokenizer.json";
pub const BPE_VOCAB_FILE: &str = "vocab.json";
pub const BPE_MERGES_FILE: &str = "merges.txt";

pub fn load_config(dir: &Path) -> Result<Config, LoadError> {
    let path = dir.join(CONFIG_FILE);
    let config: Config = read_json(&path)?;
    config
        .validate()
        .map_err(|e| LoadError::invalid(&path, e))?;
    Ok(config)
}

pub fn load_tokenizer(dir: &Path, config: &Config) -> Result<Tokenizer, LoadError> {
    let tokenizer = match config.tokenizer.as_deref() {
        Some("char") => {
            let path = dir.join(CHAR_TOKENIZER_FILE);
            let json = read_to_string(&path)?;
            Tokenizer::Char(
                CharTokenizer::from_json(&json).map_err(|e| LoadError::invalid(&path, e))?,
            )
        }
        None | Some("bpe") => {
            let vocab_path = dir.join(BPE_VOCAB_FILE);
            let merges_path = dir.join(BPE_MERGES_FILE);
            let vocab: HashMap<String, usize> = read_json(&vocab_path)?;
            let merges = read_to_string(&merges_path)?;
            Tokenizer::Bpe(
                Bpe::new(&vocab, &merges).map_err(|e| LoadError::invalid(&merges_path, e))?,
            )
        }
        Some(other) => {
            return Err(LoadError::invalid(
                &dir.join(CONFIG_FILE),
                format!("unknown tokenizer {other:?}, expected \"char\" or none (gpt-2's bpe)"),
            ))
        }
    };
    if tokenizer.vocab_size() != config.vocab_size {
        return Err(LoadError::invalid(
            &dir.join(CONFIG_FILE),
            format!(
                "vocab_size is {} but the {} tokenizer has {} tokens",
                config.vocab_size,
                tokenizer.kind(),
                tokenizer.vocab_size()
            ),
        ));
    }
    Ok(tokenizer)
}

pub fn load_model(dir: &Path, config: Config) -> Result<Gpt, LoadError> {
    let path: PathBuf = dir.join(WEIGHTS_FILE);
    let mut st = safetensors::load(&path).map_err(|source| LoadError::Io {
        path: path.clone(),
        source,
    })?;
    Gpt::from_safetensors(config, &mut st, &path)
}

/// the tokenizer is loaded first since it's quick and catches a wrong folder before
/// reading hundreds of megabytes of weights
pub fn load(dir: &Path) -> Result<(Gpt, Tokenizer), LoadError> {
    let config = load_config(dir)?;
    let tokenizer = load_tokenizer(dir, &config)?;
    let model = load_model(dir, config)?;
    Ok((model, tokenizer))
}

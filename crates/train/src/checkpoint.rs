//! checkpoints use the hugging face gpt-2 layout (config.json, model.safetensors) plus
//! tokenizer.json

use std::{fs, io, path::Path};

use rand::{rngs::StdRng, SeedableRng};
use serde_json::json;
use tensor::{safetensors, Tensor};

use crate::{
    data::CharTokenizer,
    model::{Gpt, GptConfig},
};

pub const CONFIG_FILE: &str = "config.json";
pub const WEIGHTS_FILE: &str = "model.safetensors";
pub const TOKENIZER_FILE: &str = "tokenizer.json";

pub fn save(dir: &Path, model: &Gpt, tokenizer: &CharTokenizer) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    let c = &model.config;
    // the extra keys make it a valid hf GPT2Config
    let config = json!({
        "model_type": "gpt2",
        "architectures": ["GPT2LMHeadModel"],
        "vocab_size": c.vocab_size,
        "n_positions": c.n_positions,
        "n_ctx": c.n_positions,
        "n_embd": c.n_embd,
        "n_layer": c.n_layer,
        "n_head": c.n_head,
        "layer_norm_epsilon": c.layer_norm_epsilon,
        "activation_function": "gelu_new",
        "resid_pdrop": 0.0,
        "embd_pdrop": 0.0,
        "attn_pdrop": 0.0,
        "tie_word_embeddings": true,
        "bos_token_id": null,
        "eos_token_id": null,
        "tokenizer": "char",
    });
    fs::write(
        dir.join(CONFIG_FILE),
        serde_json::to_string_pretty(&config)? + "\n",
    )?;
    fs::write(
        dir.join(TOKENIZER_FILE),
        serde_json::to_string(tokenizer)? + "\n",
    )?;
    let state = model.state_dict();
    let named: Vec<(&str, &Tensor)> = state.iter().map(|(n, t)| (n.as_str(), t)).collect();
    safetensors::save(dir.join(WEIGHTS_FILE), &named, &model.metadata())
}

pub fn load_config(dir: &Path) -> io::Result<GptConfig> {
    let path = dir.join(CONFIG_FILE);
    let text = fs::read_to_string(&path)
        .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
    let config: GptConfig = serde_json::from_str(&text)?;
    config
        .validate()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(config)
}

pub fn load(dir: &Path) -> io::Result<(Gpt, CharTokenizer)> {
    let config = load_config(dir)?;
    let tokenizer_json = fs::read_to_string(dir.join(TOKENIZER_FILE))?;
    let tokenizer: CharTokenizer = serde_json::from_str(&tokenizer_json)?;
    let model = Gpt::new(config, &mut StdRng::seed_from_u64(0));
    model.load_state(&mut safetensors::load(dir.join(WEIGHTS_FILE))?)?;
    Ok((model, tokenizer))
}

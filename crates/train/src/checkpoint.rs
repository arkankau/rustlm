//! Saving and loading trained models.
//!
//! A checkpoint is a directory laid out like a Hugging Face GPT-2 model:
//!
//! ```text
//! checkpoints/shakespeare/
//!   config.json        # GPT-2 config keys (vocab_size, n_positions, n_embd, n_layer, n_head, ...)
//!   model.safetensors  # F32 weights named exactly like GPT-2's (wte.weight, h.0.attn.c_attn.weight, ...)
//!   tokenizer.json     # {"type": "char", "vocab": [...]}
//! ```
//!
//! Because the config and weights use GPT-2's names and layouts, the inference program
//! can load this directory with the same code path it uses for the real GPT-2, and only
//! needs `tokenizer.json` to pick the character tokenizer instead of BPE.

use std::fs;
use std::io;
use std::path::Path;

use rand::{rngs::StdRng, SeedableRng};
use serde_json::json;
use tensor::safetensors;

use crate::data::CharTokenizer;
use crate::model::{Gpt, GptConfig};

pub const CONFIG_FILE: &str = "config.json";
pub const WEIGHTS_FILE: &str = "model.safetensors";
pub const TOKENIZER_FILE: &str = "tokenizer.json";

pub fn save(dir: &Path, model: &Gpt, tokenizer: &CharTokenizer) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    let c = &model.config;
    // Extra keys make the file a valid HF GPT2Config (n_ctx, activation, no dropout, tied head).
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
        // GPT-2's defaults (50256) are outside a character vocabulary.
        "bos_token_id": null,
        "eos_token_id": null,
        "tokenizer": "char",
    });
    fs::write(dir.join(CONFIG_FILE), serde_json::to_string_pretty(&config)? + "\n")?;
    fs::write(dir.join(TOKENIZER_FILE), serde_json::to_string(tokenizer)? + "\n")?;
    let state = model.state_dict();
    let named: Vec<(&str, &tensor::Tensor)> = state.iter().map(|(n, t)| (n.as_str(), t)).collect();
    safetensors::save(dir.join(WEIGHTS_FILE), &named, &model.metadata())
}

pub fn load_config(dir: &Path) -> io::Result<GptConfig> {
    let text = fs::read_to_string(dir.join(CONFIG_FILE))
        .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", dir.join(CONFIG_FILE).display())))?;
    let config: GptConfig = serde_json::from_str(&text)?;
    config.validate().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(config)
}

pub fn load(dir: &Path) -> io::Result<(Gpt, CharTokenizer)> {
    let config = load_config(dir)?;
    let tokenizer: CharTokenizer = serde_json::from_str(&fs::read_to_string(dir.join(TOKENIZER_FILE))?)?;
    // Weights are overwritten immediately, so the init RNG doesn't matter.
    let model = Gpt::new(config, &mut StdRng::seed_from_u64(0));
    model.load_state(&mut safetensors::load(dir.join(WEIGHTS_FILE))?)?;
    Ok((model, tokenizer))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_load_roundtrip() {
        let dir = std::env::temp_dir().join(format!("rustlm-ckpt-test-{}", std::process::id()));
        let tok = CharTokenizer::from_text("abcde \n");
        let cfg = GptConfig {
            vocab_size: tok.vocab_size(),
            n_positions: 8,
            n_embd: 8,
            n_layer: 1,
            n_head: 2,
            layer_norm_epsilon: 1e-5,
        };
        let model = Gpt::new(cfg.clone(), &mut StdRng::seed_from_u64(7));
        save(&dir, &model, &tok).unwrap();
        let (loaded, tok2) = load(&dir).unwrap();
        assert_eq!(loaded.config, cfg);
        assert_eq!(tok2, tok);
        let ids = [0, 1, 2, 3];
        assert_eq!(model.forward(&ids, 1, 4).value().data(), loaded.forward(&ids, 1, 4).value().data());
        fs::remove_dir_all(&dir).unwrap();
    }
}

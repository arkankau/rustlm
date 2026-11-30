//! runs gpt-2 format models: openai's pretrained gpt-2, or a model trained by `train`.
//!
//! only depends on the shared `tensor` crate. the training crate's autograd graph is
//! never involved: the two halves of the project meet only at the checkpoint files

pub mod checkpoint;
pub mod config;
pub mod error;
pub mod eval;
pub mod generate;
pub mod kv_cache;
pub mod model;
pub mod sampling;
pub mod tokenizer;

pub use config::Config;
pub use error::LoadError;
pub use generate::Generator;
pub use kv_cache::KvCache;
pub use model::{Gpt, Logits};
pub use sampling::Sampler;
pub use tokenizer::{StreamDecoder, Tokenizer};

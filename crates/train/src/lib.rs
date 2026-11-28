//! Training side of rustlm: a small autograd engine, GPT-2-style model, optimizer,
//! data pipeline and checkpointing. The binaries in `src/main.rs` (training) and
//! `src/bin/sample.rs` (text generation) are thin CLIs over this library.

pub mod autograd;
pub mod checkpoint;
pub mod data;
pub mod layers;
pub mod model;
pub mod optim;
pub mod trainer;

pub use autograd::{no_grad, Var};
pub use model::{Gpt, GptConfig};

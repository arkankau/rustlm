//! Shared tensor and math library.
//!
//! Everything in here is plain data + math: no autograd, no model code. Both the
//! training crate (which wraps these kernels in an autograd graph) and the
//! inference program build on it.
//!
//! * [`Tensor`]: an owned, contiguous, row-major `f32` n-d array.
//! * [`kernels`]: raw slice kernels (matmul, transpose) parallelised with rayon.
//! * [`nn`]: forward *and* backward kernels for the transformer building blocks
//!   (layer norm, GELU, causal self-attention, softmax, cross-entropy, embedding).
//! * [`safetensors`]: reading/writing the `.safetensors` format used by Hugging Face,
//!   so GPT-2 weights and our own checkpoints share one file format.

pub mod kernels;
pub mod nn;
mod ops;
pub mod safetensors;
mod tensor;

pub use tensor::Tensor;

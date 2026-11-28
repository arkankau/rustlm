//! Shared tensor and math library used by training and inference.

pub mod kernels;
pub mod nn;
mod ops;
pub mod safetensors;
mod tensor;

pub use tensor::Tensor;

// shared by the test files: a small random model written by the *training* crate, so the
// tests exercise the real checkpoint contract between the two halves
#![allow(dead_code)]

use std::{
    env, fs,
    path::{Path, PathBuf},
    process,
    sync::atomic::{AtomicUsize, Ordering},
};

use rand::{rngs::StdRng, Rng, SeedableRng};
use tensor::Tensor;
use train::{checkpoint, data::CharTokenizer, Gpt, GptConfig};

pub const TEXT: &str =
    "To be, or not to be, that is the question:\nWhether 'tis nobler in the mind to suffer\n";

/// a temp folder removed on drop
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(name: &str) -> Self {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let n = COUNT.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("rustlm-infer-{name}-{}-{n}", process::id()));
        let _ = fs::remove_dir_all(&dir);
        Self(dir)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub fn tiny_config(vocab_size: usize) -> GptConfig {
    GptConfig {
        vocab_size,
        n_positions: 16,
        n_embd: 16,
        n_layer: 2,
        n_head: 4,
        layer_norm_epsilon: 1e-5,
    }
}

/// a training-crate model where every parameter (layer norms and biases too, which start
/// at 1 and 0) is random, so loading the wrong tensor anywhere changes the output
pub fn random_train_model(seed: u64) -> (Gpt, CharTokenizer) {
    let tok = CharTokenizer::from_text(TEXT);
    let mut rng = StdRng::seed_from_u64(seed);
    let model = Gpt::new(tiny_config(tok.vocab_size()), &mut rng);
    for (_, p) in model.named_params() {
        let shape = p.shape();
        let noise = Tensor::randn(&shape, 0.3, &mut rng);
        let value = p.value().clone() + noise;
        *p.value_mut() = value;
    }
    (model, tok)
}

/// saves a random model with `train::checkpoint::save` and returns its folder
pub fn saved_checkpoint(seed: u64) -> (TempDir, Gpt, CharTokenizer) {
    let dir = TempDir::new("ckpt");
    let (model, tok) = random_train_model(seed);
    checkpoint::save(dir.path(), &model, &tok).unwrap();
    (dir, model, tok)
}

pub fn random_ids(n: usize, vocab: usize, rng: &mut impl Rng) -> Vec<usize> {
    (0..n).map(|_| rng.gen_range(0..vocab)).collect()
}

/// models/<name> at the workspace root, if it has been downloaded
pub fn downloaded_model(name: &str) -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models")
        .join(name);
    if dir.join("model.safetensors").exists() {
        Some(dir)
    } else {
        eprintln!(
            "skipping: {} not found (run scripts/download_gpt2.sh)",
            dir.display()
        );
        None
    }
}

pub fn assert_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: lengths differ");
    let worst = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(worst <= tol, "{what}: max abs diff {worst} > {tol}");
}

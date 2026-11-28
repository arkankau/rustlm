//! `train`: trains a GPT-style character model on a text file.
//!
//! ```text
//! cargo run --release -p train -- --data data/tinyshakespeare.txt --out checkpoints/shakespeare
//! ```

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use rand::{rngs::StdRng, SeedableRng};
use train::checkpoint;
use train::trainer::{self, TrainConfig};

// The autograd graph allocates and frees many large activation buffers every step.
// mimalloc reuses them; glibc's malloc returns them to the OS and pays page faults
// to get them back (about 30% slower per step).
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser)]
#[command(about = "Train a GPT-style character-level language model from scratch")]
struct Args {
    /// Training text (UTF-8).
    #[arg(long, default_value = "data/tinyshakespeare.txt")]
    data: PathBuf,
    /// Directory for the checkpoint and logs.
    #[arg(long, default_value = "checkpoints/shakespeare")]
    out: PathBuf,
    /// Start from an existing checkpoint's weights instead of a fresh model.
    #[arg(long)]
    init_from: Option<PathBuf>,
    /// Worker threads for the math kernels (default: all cores).
    #[arg(long)]
    threads: Option<usize>,
    /// Characters to sample from the best checkpoint when training finishes.
    #[arg(long, default_value_t = 500)]
    sample_tokens: usize,
    #[command(flatten)]
    config: TrainConfig,
}

fn main() -> ExitCode {
    let args = Args::parse();
    if let Some(n) = args.threads {
        rayon::ThreadPoolBuilder::new().num_threads(n).build_global().expect("thread pool already initialised");
    }
    let text = match std::fs::read_to_string(&args.data) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: can't read {}: {e}", args.data.display());
            eprintln!("hint: run scripts/download_shakespeare.sh to fetch the dataset");
            return ExitCode::FAILURE;
        }
    };
    let summary = match trainer::train(&text, &args.out, &args.config, args.init_from.as_deref()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "done in {:.1} min | val loss {:.4} -> {:.4} (best) | checkpoint: {}",
        summary.seconds / 60.0,
        summary.initial_val_loss,
        summary.best_val_loss,
        args.out.display()
    );

    if args.sample_tokens > 0 {
        let (model, tokenizer) = match checkpoint::load(&args.out) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("error: reloading checkpoint: {e}");
                return ExitCode::FAILURE;
            }
        };
        let prompt = tokenizer.encode("\n").unwrap_or_else(|_| vec![0]);
        let mut rng = StdRng::seed_from_u64(args.config.seed);
        let out = model.generate(&prompt, args.sample_tokens, 0.8, Some(40), &mut rng);
        println!("\n--- sample (temperature 0.8, top-k 40) ---{}", tokenizer.decode(&out));
    }
    ExitCode::SUCCESS
}

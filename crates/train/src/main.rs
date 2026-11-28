//! Trains a character-level GPT on a text file.

use std::error::Error;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use rand::{rngs::StdRng, SeedableRng};
use train::checkpoint;
use train::trainer::{self, TrainConfig};

// glibc returns freed activation buffers to the OS each step; mimalloc reuses them (~30% faster).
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
    match run(Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: Args) -> Result<(), Box<dyn Error>> {
    if let Some(n) = args.threads {
        rayon::ThreadPoolBuilder::new().num_threads(n).build_global()?;
    }
    let text = fs::read_to_string(&args.data).map_err(|e| {
        format!("can't read {}: {e} (run scripts/download_shakespeare.sh to fetch the dataset)", args.data.display())
    })?;
    let summary = trainer::train(&text, &args.out, &args.config, args.init_from.as_deref())?;
    println!(
        "done in {:.1} min | val loss {:.4} -> {:.4} (best) | checkpoint: {}",
        summary.seconds / 60.0,
        summary.initial_val_loss,
        summary.best_val_loss,
        args.out.display()
    );

    if args.sample_tokens > 0 {
        let (model, tokenizer) = checkpoint::load(&args.out)?;
        let prompt = tokenizer.encode("\n").unwrap_or_else(|_| vec![0]);
        let mut rng = StdRng::seed_from_u64(args.config.seed);
        let out = model.generate(&prompt, args.sample_tokens, 0.8, Some(40), &mut rng);
        println!("\n--- sample (temperature 0.8, top-k 40) ---{}", tokenizer.decode(&out));
    }
    Ok(())
}

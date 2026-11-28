//! Streams text generated from a trained checkpoint.

use std::error::Error;
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use rand::{rngs::StdRng, SeedableRng};
use train::{checkpoint, no_grad};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser)]
#[command(about = "Generate text from a model trained with `train`")]
struct Args {
    /// Checkpoint directory written by `train`.
    #[arg(long, default_value = "checkpoints/shakespeare")]
    checkpoint: PathBuf,
    /// Text to continue.
    #[arg(long, default_value = "\n")]
    prompt: String,
    /// Characters to generate.
    #[arg(long, default_value_t = 500)]
    tokens: usize,
    /// Sampling temperature; 0 = greedy.
    #[arg(long, default_value_t = 0.8)]
    temperature: f32,
    /// Sample only from the k most likely characters (0 = no limit).
    #[arg(long, default_value_t = 40)]
    top_k: usize,
    #[arg(long, default_value_t = 42)]
    seed: u64,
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
    let (model, tokenizer) =
        checkpoint::load(&args.checkpoint).map_err(|e| format!("loading {}: {e}", args.checkpoint.display()))?;
    let mut tokens = tokenizer.encode(&args.prompt)?;
    if tokens.is_empty() {
        return Err("prompt must not be empty".into());
    }
    let mut rng = StdRng::seed_from_u64(args.seed);
    let top_k = (args.top_k > 0).then_some(args.top_k);
    let _guard = no_grad();
    let mut stdout = std::io::stdout().lock();
    write!(stdout, "{}", args.prompt)?;
    for _ in 0..args.tokens {
        tokens = model.generate(&tokens, 1, args.temperature, top_k, &mut rng);
        write!(stdout, "{}", tokenizer.decode(&tokens[tokens.len() - 1..]))?;
        stdout.flush()?;
    }
    writeln!(stdout)?;
    Ok(())
}

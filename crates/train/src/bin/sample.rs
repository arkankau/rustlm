//! `sample`: generates text from a trained checkpoint (streamed as it is produced).
//!
//! ```text
//! cargo run --release -p train --bin sample -- --prompt "ROMEO:" --tokens 500
//! ```

use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use rand::{rngs::StdRng, SeedableRng};
use train::{checkpoint, no_grad};

// The autograd graph allocates and frees many large activation buffers every step.
// mimalloc reuses them; glibc's malloc returns them to the OS and pays page faults
// to get them back (about 30% slower per step).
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
    let args = Args::parse();
    let (model, tokenizer) = match checkpoint::load(&args.checkpoint) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: loading {}: {e}", args.checkpoint.display());
            return ExitCode::FAILURE;
        }
    };
    let mut tokens = match tokenizer.encode(&args.prompt) {
        Ok(t) if !t.is_empty() => t,
        Ok(_) => {
            eprintln!("error: prompt must not be empty");
            return ExitCode::FAILURE;
        }
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut rng = StdRng::seed_from_u64(args.seed);
    let top_k = (args.top_k > 0).then_some(args.top_k);
    let _guard = no_grad();
    let mut stdout = std::io::stdout().lock();
    write!(stdout, "{}", args.prompt).ok();
    for _ in 0..args.tokens {
        // Generate one token at a time so output streams to the terminal.
        tokens = model.generate(&tokens, 1, args.temperature, top_k, &mut rng);
        write!(stdout, "{}", tokenizer.decode(&tokens[tokens.len() - 1..])).ok();
        stdout.flush().ok();
    }
    writeln!(stdout).ok();
    ExitCode::SUCCESS
}

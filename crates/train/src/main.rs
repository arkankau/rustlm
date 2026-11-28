use std::{error::Error, fs, path::PathBuf, process::ExitCode};

use clap::Parser;
use rand::{rngs::StdRng, SeedableRng};
use train::{
    checkpoint,
    trainer::{self, TrainConfig},
};

// the system allocator hands activation buffers back to the os every step, mimalloc
// keeps them around (about 30% faster)
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser)]
#[command(about = "train a character-level gpt from scratch")]
struct Args {
    /// training text (utf-8)
    #[arg(long, default_value = "data/tinyshakespeare.txt")]
    data: PathBuf,
    /// where to write the checkpoint and logs
    #[arg(long, default_value = "checkpoints/shakespeare")]
    out: PathBuf,
    /// start from this checkpoint's weights instead of a new model
    #[arg(long)]
    init_from: Option<PathBuf>,
    /// threads for the kernels (default is all cores)
    #[arg(long)]
    threads: Option<usize>,
    /// characters to sample from the best checkpoint at the end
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
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build_global()?;
    }
    let text = fs::read_to_string(&args.data).map_err(|e| {
        format!(
            "can't read {}: {e} (run scripts/download_shakespeare.sh to get the dataset)",
            args.data.display()
        )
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
        println!(
            "\n--- sample (temperature 0.8, top-k 40) ---{}",
            tokenizer.decode(&out)
        );
    }
    Ok(())
}

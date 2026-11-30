// `infer generate` and `infer eval` for any gpt-2 format model folder

use std::{
    error::Error,
    io::{self, Write},
    path::{Path, PathBuf},
    process::ExitCode,
    thread,
    time::Instant,
};

use clap::{Args, Parser, Subcommand};
use infer::{checkpoint, eval, Generator, Gpt, Sampler, StreamDecoder, Tokenizer};
use rand::{rngs::StdRng, SeedableRng};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser)]
#[command(about = "run a gpt-2 format model: openai's gpt-2, or one trained with `train`")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// continue a prompt
    Generate(GenerateArgs),
    /// measure how well the model predicts a text (bits per character)
    Eval(EvalArgs),
}

#[derive(Args)]
struct GenerateArgs {
    /// model folder: models/gpt2 (scripts/download_gpt2.sh) or a `train` checkpoint
    #[arg(long, default_value = "models/gpt2")]
    model: PathBuf,
    /// text to continue; empty starts a fresh document (gpt-2) or a new line (char models)
    #[arg(long, default_value = "")]
    prompt: String,
    /// new tokens per sample
    #[arg(long, default_value_t = 200)]
    tokens: usize,
    /// 0 always picks the most likely token
    #[arg(long, default_value_t = 0.8)]
    temperature: f32,
    /// only sample from the k most likely tokens (0 = no limit)
    #[arg(long, default_value_t = 40)]
    top_k: usize,
    /// only sample from the most likely tokens covering this much probability (1 = no limit)
    #[arg(long, default_value_t = 1.0)]
    top_p: f32,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// independent continuations, generated in parallel on threads sharing one model
    #[arg(long, default_value_t = 1)]
    num_samples: usize,
    /// keep going after gpt-2 ends the document with <|endoftext|>
    #[arg(long)]
    ignore_eos: bool,
    /// rerun the whole context for every token, to measure what the kv cache saves
    #[arg(long)]
    no_cache: bool,
    /// print timing to stderr
    #[arg(long)]
    stats: bool,
}

#[derive(Args)]
struct EvalArgs {
    #[arg(long, default_value = "models/gpt2")]
    model: PathBuf,
    #[arg(long, default_value = "data/tinyshakespeare.txt")]
    text: PathBuf,
    /// score the last part of the file, the same validation split `train` holds out
    #[arg(long, default_value_t = 0.1)]
    fraction: f64,
    /// stop after this many context-length windows (0 = all)
    #[arg(long, default_value_t = 0)]
    max_windows: usize,
}

fn main() -> ExitCode {
    let result = match Cli::parse().command {
        Command::Generate(args) => generate(args),
        Command::Eval(args) => evaluate(args),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn load(dir: &Path) -> Result<(Gpt, Tokenizer), Box<dyn Error>> {
    let t0 = Instant::now();
    let (model, tokenizer) = checkpoint::load(dir)?;
    let c = &model.config;
    eprintln!(
        "loaded {} in {:.1}s: {:.1}M params, {} layers, {} heads, {}-dim, context {}, {} tokenizer ({} tokens)",
        dir.display(),
        t0.elapsed().as_secs_f64(),
        model.num_params() as f64 / 1e6,
        c.n_layer,
        c.n_head,
        c.n_embd,
        c.n_positions,
        tokenizer.kind(),
        tokenizer.vocab_size(),
    );
    Ok((model, tokenizer))
}

fn generate(args: GenerateArgs) -> Result<(), Box<dyn Error>> {
    if args.num_samples == 0 {
        return Err("--num-samples must be at least 1".into());
    }
    let (model, tokenizer) = load(&args.model)?;
    let mut prompt = tokenizer.encode(&args.prompt)?;
    if prompt.is_empty() {
        prompt = match tokenizer.end_of_text() {
            // gpt-2 saw <|endoftext|> before every document in training
            Some(eot) => vec![eot],
            None => tokenizer.encode("\n")?,
        };
    }
    let sampler = Sampler {
        temperature: args.temperature,
        top_k: (args.top_k > 0).then_some(args.top_k),
        top_p: (args.top_p < 1.0).then_some(args.top_p),
    };
    let stop = if args.ignore_eos {
        None
    } else {
        tokenizer.end_of_text()
    };
    let generator = |seed: u64| {
        let g = Generator::new(&model, &prompt, sampler, StdRng::seed_from_u64(seed));
        if args.no_cache {
            g.without_cache()
        } else {
            g
        }
    };

    if args.num_samples == 1 {
        // stream tokens as they come
        let mut out = io::stdout().lock();
        write!(out, "{}", args.prompt)?;
        out.flush()?;
        let mut decoder = StreamDecoder::new();
        let t0 = Instant::now();
        let mut first_token = None;
        let mut count = 0usize;
        for token in generator(args.seed).take(args.tokens) {
            if Some(token) == stop {
                break;
            }
            write!(out, "{}", decoder.push(&tokenizer.decode_bytes(&[token])))?;
            out.flush()?;
            count += 1;
            first_token.get_or_insert_with(|| t0.elapsed());
        }
        writeln!(out, "{}", decoder.finish())?;
        if args.stats {
            let total = t0.elapsed().as_secs_f64();
            let first = first_token.map_or(total, |d| d.as_secs_f64());
            eprintln!(
                "{} prompt tokens; first token after {:.0} ms; {count} tokens at {:.1} tokens/s after that{}",
                prompt.len(),
                first * 1e3,
                count.saturating_sub(1) as f64 / (total - first).max(1e-9),
                if args.no_cache { " (no kv cache)" } else { "" },
            );
        }
        return Ok(());
    }

    // the model is only read during generation (each sample has its own kv cache), so
    // scoped threads can share a plain &Gpt; no Arc or Mutex needed
    let t0 = Instant::now();
    let samples: Vec<Vec<usize>> = thread::scope(|s| {
        let handles: Vec<_> = (0..args.num_samples as u64)
            .map(|i| {
                let generator = &generator;
                s.spawn(move || {
                    generator(args.seed + i)
                        .take(args.tokens)
                        .take_while(|&t| Some(t) != stop)
                        .collect()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("generation thread panicked"))
            .collect()
    });
    let elapsed = t0.elapsed().as_secs_f64();
    for (i, sample) in samples.iter().enumerate() {
        println!(
            "--- sample {} ---\n{}{}\n",
            i + 1,
            args.prompt,
            tokenizer.decode(sample)
        );
    }
    if args.stats {
        let total: usize = samples.iter().map(Vec::len).sum();
        eprintln!(
            "{} samples, {total} tokens in {elapsed:.2}s: {:.1} tokens/s overall",
            samples.len(),
            total as f64 / elapsed
        );
    }
    Ok(())
}

fn evaluate(args: EvalArgs) -> Result<(), Box<dyn Error>> {
    let text =
        std::fs::read_to_string(&args.text).map_err(|e| format!("{}: {e}", args.text.display()))?;
    let (model, tokenizer) = load(&args.model)?;
    let part = eval::validation_split(&text, args.fraction);
    let t0 = Instant::now();
    let max_windows = (args.max_windows > 0).then_some(args.max_windows);
    let score = eval::evaluate(&model, &tokenizer, part, max_windows, |done, total| {
        eprint!("\rwindow {done}/{total}");
    })?;
    eprintln!(" ({:.1}s)", t0.elapsed().as_secs_f64());
    if score.tokens == 0 {
        return Err("the text is too short to score (it needs at least two tokens)".into());
    }
    println!(
        "{}: {} tokens covering {} characters of {}",
        args.model.display(),
        score.tokens,
        score.chars,
        args.text.display()
    );
    println!("loss {:.4} nats/token", score.nats_per_token());
    println!("     {:.4} bits/character", score.bits_per_char());
    Ok(())
}

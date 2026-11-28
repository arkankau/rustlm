//! training loop

use std::{
    fs::{self, File},
    io::{self, BufWriter, Write},
    path::Path,
    time::Instant,
};

use rand::{rngs::StdRng, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::{
    autograd::no_grad,
    checkpoint,
    data::{CharTokenizer, Dataset, Split},
    model::{Gpt, GptConfig},
    optim::{clip_grad_norm, cosine_lr, AdamW},
};

/// training settings, also the `train` cli flags, saved as train_config.json
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, clap::Args)]
pub struct TrainConfig {
    /// number of transformer blocks
    #[arg(long, default_value_t = DEFAULT.n_layer)]
    pub n_layer: usize,
    /// attention heads per block
    #[arg(long, default_value_t = DEFAULT.n_head)]
    pub n_head: usize,
    /// embedding width
    #[arg(long, default_value_t = DEFAULT.n_embd)]
    pub n_embd: usize,
    /// context length in characters
    #[arg(long, default_value_t = DEFAULT.block_size)]
    pub block_size: usize,
    /// sequences per step
    #[arg(long, default_value_t = DEFAULT.batch_size)]
    pub batch_size: usize,
    /// number of optimizer steps
    #[arg(long, default_value_t = DEFAULT.max_steps)]
    pub max_steps: usize,
    /// peak learning rate
    #[arg(long, default_value_t = DEFAULT.lr)]
    pub lr: f32,
    /// learning rate at the end of the cosine decay
    #[arg(long, default_value_t = DEFAULT.min_lr)]
    pub min_lr: f32,
    /// linear warmup steps
    #[arg(long, default_value_t = DEFAULT.warmup_steps)]
    pub warmup_steps: usize,
    #[arg(long, default_value_t = DEFAULT.weight_decay)]
    pub weight_decay: f32,
    /// adam beta2
    #[arg(long, default_value_t = DEFAULT.beta2)]
    pub beta2: f32,
    /// max total grad norm
    #[arg(long, default_value_t = DEFAULT.grad_clip)]
    pub grad_clip: f32,
    /// evaluate every n steps, and save if val loss improved
    #[arg(long, default_value_t = DEFAULT.eval_interval)]
    pub eval_interval: usize,
    /// batches averaged per evaluation
    #[arg(long, default_value_t = DEFAULT.eval_iters)]
    pub eval_iters: usize,
    /// print progress every n steps
    #[arg(long, default_value_t = DEFAULT.log_interval)]
    pub log_interval: usize,
    #[arg(long, default_value_t = DEFAULT.seed)]
    pub seed: u64,
    /// fraction of the text held out for validation
    #[arg(long, default_value_t = DEFAULT.val_fraction)]
    pub val_fraction: f64,
}

pub const DEFAULT: TrainConfig = TrainConfig {
    n_layer: 4,
    n_head: 4,
    n_embd: 128,
    block_size: 128,
    batch_size: 32,
    max_steps: 3000,
    lr: 1e-3,
    min_lr: 1e-4,
    warmup_steps: 100,
    weight_decay: 0.1,
    beta2: 0.99,
    grad_clip: 1.0,
    eval_interval: 250,
    eval_iters: 20,
    log_interval: 10,
    seed: 1337,
    val_fraction: 0.1,
};

impl Default for TrainConfig {
    fn default() -> Self {
        DEFAULT
    }
}

#[derive(Debug, Clone)]
pub struct TrainSummary {
    pub initial_val_loss: f32,
    pub best_val_loss: f32,
    pub final_train_loss: f32,
    pub seconds: f64,
}

/// mean (train, val) loss over eval_iters batches, same seed every time
pub fn estimate_loss(model: &Gpt, data: &Dataset, cfg: &TrainConfig, seq: usize) -> (f32, f32) {
    let _guard = no_grad();
    let mut rng = StdRng::seed_from_u64(cfg.seed ^ 0x5EED_E7A1);
    let mut mean = |split| {
        let total: f32 = data
            .batches(split, cfg.batch_size, seq, &mut rng)
            .take(cfg.eval_iters)
            .map(|(x, y)| model.loss(&x, &y, cfg.batch_size, seq).item())
            .sum();
        total / cfg.eval_iters.max(1) as f32
    };
    (mean(Split::Train), mean(Split::Val))
}

/// writes the checkpoint and csv logs into out_dir
pub fn train(
    text: &str,
    out_dir: &Path,
    cfg: &TrainConfig,
    init_from: Option<&Path>,
) -> io::Result<TrainSummary> {
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let (model, tokenizer) = match init_from {
        Some(dir) => {
            println!("initialising from {}", dir.display());
            checkpoint::load(dir)?
        }
        None => {
            let tokenizer = CharTokenizer::from_text(text);
            let config = GptConfig {
                vocab_size: tokenizer.vocab_size(),
                n_positions: cfg.block_size,
                n_embd: cfg.n_embd,
                n_layer: cfg.n_layer,
                n_head: cfg.n_head,
                layer_norm_epsilon: 1e-5,
            };
            config
                .validate()
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
            (Gpt::new(config, &mut rng), tokenizer)
        }
    };
    let seq = cfg.block_size.min(model.config.n_positions);
    let tokens = tokenizer
        .encode(text)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let data = Dataset::new(tokens, cfg.val_fraction);

    println!(
        "model: {} layers, {} heads, {} embd, context {} | {:.2}M parameters",
        model.config.n_layer,
        model.config.n_head,
        model.config.n_embd,
        model.config.n_positions,
        model.num_params() as f64 / 1e6
    );
    println!(
        "data: vocab {} | {} train / {} val tokens | {} tokens per step | {} threads",
        tokenizer.vocab_size(),
        data.train.len(),
        data.val.len(),
        cfg.batch_size * seq,
        rayon::current_num_threads()
    );

    fs::create_dir_all(out_dir)?;
    fs::write(
        out_dir.join("train_config.json"),
        serde_json::to_string_pretty(cfg)? + "\n",
    )?;
    let mut step_log = BufWriter::new(File::create(out_dir.join("train_log.csv"))?);
    writeln!(step_log, "step,loss,lr,grad_norm,ms")?;
    let mut eval_log = BufWriter::new(File::create(out_dir.join("eval_log.csv"))?);
    writeln!(eval_log, "step,train_loss,val_loss,elapsed_s")?;

    let params = model.params();
    let mut opt = AdamW::new(params.clone(), cfg.weight_decay);
    opt.beta2 = cfg.beta2;

    let start = Instant::now();
    let mut initial_val_loss = f32::NAN;
    let mut best_val_loss = f32::INFINITY;
    let mut final_train_loss = f32::NAN;
    let eval_interval = cfg.eval_interval.max(1);
    let log_interval = cfg.log_interval.max(1);
    let mut train_batches = data.batches(Split::Train, cfg.batch_size, seq, &mut rng);

    for step in 0..=cfg.max_steps {
        if step % eval_interval == 0 || step == cfg.max_steps {
            let (train_loss, val_loss) = estimate_loss(&model, &data, cfg, seq);
            let elapsed = start.elapsed().as_secs_f64();
            writeln!(
                eval_log,
                "{step},{train_loss:.5},{val_loss:.5},{elapsed:.1}"
            )?;
            eval_log.flush()?;
            if step == 0 {
                initial_val_loss = val_loss;
            }
            let mut note = String::new();
            if val_loss < best_val_loss {
                best_val_loss = val_loss;
                checkpoint::save(out_dir, &model, &tokenizer)?;
                note = format!(" | saved to {}", out_dir.display());
            }
            println!("eval step {step:5} | train {train_loss:.4} | val {val_loss:.4} | {elapsed:.0}s{note}");
        }
        if step == cfg.max_steps {
            break;
        }

        let t0 = Instant::now();
        let lr = cosine_lr(step, cfg.warmup_steps, cfg.max_steps, cfg.lr, cfg.min_lr);
        let (x, y) = train_batches.next().expect("batches() never ends");
        let loss = model.loss(&x, &y, cfg.batch_size, seq);
        let loss_value = loss.item();
        if !loss_value.is_finite() {
            return Err(io::Error::other(format!(
                "loss became {loss_value} at step {step}, try a lower --lr"
            )));
        }
        loss.backward();
        drop(loss); // frees the graph's activations
        let grad_norm = clip_grad_norm(&params, cfg.grad_clip);
        opt.step(lr);
        opt.zero_grad();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        final_train_loss = loss_value;

        writeln!(
            step_log,
            "{step},{loss_value:.5},{lr:.6e},{grad_norm:.4},{ms:.1}"
        )?;
        if step % log_interval == 0 {
            let tok_per_s = (cfg.batch_size * seq) as f64 / (ms / 1e3);
            println!(
                "step {step:5} | loss {loss_value:.4} | lr {lr:.2e} | grad norm {grad_norm:6.3} | {ms:6.1} ms | {tok_per_s:7.0} tok/s"
            );
        }
    }
    step_log.flush()?;
    Ok(TrainSummary {
        initial_val_loss,
        best_val_loss,
        final_train_loss,
        seconds: start.elapsed().as_secs_f64(),
    })
}

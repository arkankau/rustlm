// times each phase of a training step
// usage: cargo run --release -p train --example profile_step

use std::time::Instant;

use rand::{rngs::StdRng, Rng, SeedableRng};
use train::{
    optim::{clip_grad_norm, AdamW},
    Gpt, GptConfig,
};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() {
    let cfg = GptConfig {
        vocab_size: 65,
        n_positions: 128,
        n_embd: 128,
        n_layer: 4,
        n_head: 4,
        layer_norm_epsilon: 1e-5,
    };
    let (batch, seq) = (32, 128);
    let mut rng = StdRng::seed_from_u64(0);
    let model = Gpt::new(cfg, &mut rng);
    let params = model.params();
    let mut opt = AdamW::new(params.clone(), 0.1);
    let ids: Vec<usize> = (0..batch * seq).map(|_| rng.gen_range(0..65)).collect();
    let targets: Vec<usize> = (0..batch * seq).map(|_| rng.gen_range(0..65)).collect();

    let mut totals = [0.0f64; 5];
    let steps = 10;
    for step in 0..steps + 2 {
        let t0 = Instant::now();
        let loss = model.loss(&ids, &targets, batch, seq);
        let t1 = Instant::now();
        loss.backward();
        let t2 = Instant::now();
        drop(loss);
        let t3 = Instant::now();
        clip_grad_norm(&params, 1.0);
        opt.step(1e-3);
        opt.zero_grad();
        let t4 = Instant::now();
        if step >= 2 {
            for (i, d) in [t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0]
                .iter()
                .enumerate()
            {
                totals[i] += d.as_secs_f64() * 1e3 / steps as f64;
            }
        }
    }
    println!(
        "{} threads | B={batch} T={seq}",
        rayon::current_num_threads()
    );
    for (name, ms) in ["forward", "backward", "free graph", "clip + adamw", "total"]
        .iter()
        .zip(totals)
    {
        println!("{name:<14} {ms:7.1} ms");
    }
}

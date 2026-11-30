// time per generated token at different context lengths, with and without the kv cache
// usage: cargo run --release -p infer --example bench_decode [-- models/gpt2]

use std::{path::PathBuf, time::Instant};

use infer::{checkpoint, Logits};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() {
    let dir = PathBuf::from(std::env::args().nth(1).unwrap_or("models/gpt2".into()));
    let (model, _) = checkpoint::load(&dir).expect("load model");
    let v = model.config.vocab_size;
    let n_pos = model.config.n_positions;
    println!(
        "{}: {} threads",
        dir.display(),
        std::thread::available_parallelism().map_or(1, |n| n.get())
    );
    println!(
        "{:>8} {:>14} {:>14} {:>9}",
        "context", "cached ms/tok", "rerun ms/tok", "speedup"
    );
    let reps = 20;
    for context in [16, 128, 512, n_pos - reps] {
        let ids: Vec<usize> = (0..context + reps).map(|i| (i * 7919) % v).collect();

        // prefill `context` tokens, then time decoding `reps` more one at a time
        let mut cache = model.new_cache();
        let _ = model.forward(&ids[..context], &mut cache, Logits::Last);
        let t0 = Instant::now();
        for i in context..context + reps {
            let _ = model.forward(&ids[i..=i], &mut cache, Logits::Last);
        }
        let cached = t0.elapsed().as_secs_f64() / reps as f64;

        // what generating costs without a cache: the whole context every token
        let rerun_reps = 3;
        let t0 = Instant::now();
        for _ in 0..rerun_reps {
            cache.clear();
            let _ = model.forward(&ids[..=context], &mut cache, Logits::Last);
        }
        let rerun = t0.elapsed().as_secs_f64() / rerun_reps as f64;
        println!(
            "{context:>8} {:>14.2} {:>14.1} {:>8.0}x",
            cached * 1e3,
            rerun * 1e3,
            rerun / cached
        );
    }
}

// kernel timings at training shapes
// usage: cargo run --release -p tensor --example bench [-- B T C]

use std::time::Instant;

use rand::{rngs::StdRng, SeedableRng};
use tensor::{nn, Tensor};

fn time<T>(reps: usize, mut f: impl FnMut() -> T) -> f64 {
    f(); // warm up
    let t0 = Instant::now();
    for _ in 0..reps {
        std::hint::black_box(f());
    }
    t0.elapsed().as_secs_f64() / reps as f64
}

fn report(name: &str, secs: f64, flops: f64) {
    println!(
        "{name:<38} {:>8.2} ms {:>8.1} GFLOP/s",
        secs * 1e3,
        flops / secs / 1e9
    );
}

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let (b, t, c) = match args[..] {
        [b, t, c] => (b, t, c),
        _ => (32, 128, 128),
    };
    let (n, v, nh) = (b * t, 65, 4);
    let mut rng = StdRng::seed_from_u64(0);
    println!(
        "B={b} T={t} C={c} ({} rows), {} threads",
        n,
        rayon::current_num_threads()
    );

    let x = Tensor::randn(&[n, c], 1.0, &mut rng);
    let h = Tensor::randn(&[n, 4 * c], 1.0, &mut rng);
    for (name, a, w) in [
        (
            "matmul c_attn  [N,C]@[C,3C]",
            &x,
            Tensor::randn(&[c, 3 * c], 1.0, &mut rng),
        ),
        (
            "matmul c_fc    [N,C]@[C,4C]",
            &x,
            Tensor::randn(&[c, 4 * c], 1.0, &mut rng),
        ),
        (
            "matmul c_proj  [N,4C]@[4C,C]",
            &h,
            Tensor::randn(&[4 * c, c], 1.0, &mut rng),
        ),
    ] {
        let (k, m) = w.dims2();
        let flops = 2.0 * (n * k * m) as f64;
        report(name, time(10, || a.matmul(&w)), flops);
        let dy = Tensor::randn(&[n, m], 1.0, &mut rng);
        report(
            "  backward dx = dy @ W^T",
            time(10, || dy.matmul_nt(&w)),
            flops,
        );
        report(
            "  backward dW = x^T @ dy",
            time(10, || a.matmul_tn(&dy)),
            flops,
        );
    }
    let wte = Tensor::randn(&[v, c], 1.0, &mut rng);
    report(
        "matmul lm_head [N,C]@[V,C]^T",
        time(10, || x.matmul_nt(&wte)),
        2.0 * (n * c * v) as f64,
    );

    let qkv = Tensor::randn(&[b, t, 3 * c], 1.0, &mut rng);
    let attn_flops = 4.0 * (b * t * t * c) as f64 / 2.0; // causal, so half the scores
    report(
        "attention forward",
        time(10, || nn::causal_attention(&qkv, nh)),
        attn_flops,
    );
    let (out, att) = nn::causal_attention(&qkv, nh);
    report(
        "attention backward",
        time(10, || nn::causal_attention_backward(&out, &qkv, &att, nh)),
        2.0 * attn_flops,
    );

    let w = Tensor::ones(&[c]);
    let bias = Tensor::zeros(&[c]);
    report(
        "layer_norm forward",
        time(10, || nn::layer_norm(&x, &w, &bias, 1e-5)),
        0.0,
    );
    report("gelu forward [N,4C]", time(10, || nn::gelu(&h)), 0.0);
    let logits = Tensor::randn(&[n, v], 1.0, &mut rng);
    let targets: Vec<usize> = (0..n).map(|i| i % v).collect();
    report(
        "cross_entropy forward",
        time(10, || nn::cross_entropy(&logits, &targets)),
        0.0,
    );
}

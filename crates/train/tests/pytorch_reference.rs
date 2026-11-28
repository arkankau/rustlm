//! Checks the Rust model against PyTorch: same weights and batch must give the same
//! logits, loss, gradients for every parameter, and loss trajectory under AdamW.
//!
//! The fixture is produced by `scripts/gen_reference.py`.

use std::path::Path;

use rand::{rngs::StdRng, SeedableRng};
use serde_json::Value;
use tensor::{safetensors, Tensor};
use train::optim::{clip_grad_norm, AdamW};
use train::{Gpt, GptConfig};

const FIXTURE: &str = "tests/fixtures/gpt_reference.safetensors";

fn as_ids(t: &Tensor) -> Vec<usize> {
    t.data().iter().map(|&x| x as usize).collect()
}

/// Asserts `|got - want| <= atol + rtol * |want|` elementwise, reporting the worst element.
fn assert_close(name: &str, got: &Tensor, want: &Tensor, rtol: f32, atol: f32) {
    assert_eq!(got.shape(), want.shape(), "{name}: shape");
    let (mut worst, mut worst_i) = (0.0f32, 0);
    for (i, (g, w)) in got.data().iter().zip(want.data()).enumerate() {
        let excess = (g - w).abs() - (atol + rtol * w.abs());
        if excess > worst {
            worst = excess;
            worst_i = i;
        }
    }
    assert!(
        worst <= 0.0,
        "{name}: element {worst_i} is {} but PyTorch says {}",
        got.data()[worst_i],
        want.data()[worst_i]
    );
}

#[test]
fn matches_pytorch_forward_backward_and_adamw() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE);
    let mut st = safetensors::load(&path).expect("missing fixture: run `python scripts/gen_reference.py`");
    let config: GptConfig = serde_json::from_str(&st.metadata["config"]).unwrap();
    let opt_cfg: Value = serde_json::from_str(&st.metadata["optimizer"]).unwrap();

    let model = Gpt::new(config.clone(), &mut StdRng::seed_from_u64(0));
    // Load weights by name; the fixture's extra entries (grads, inputs, ...) are left behind.
    model.load_state(&mut st).unwrap();
    let ids = st.take("ids").unwrap();
    let (batch, seq) = ids.dims2();
    let ids = as_ids(&ids);
    let targets = as_ids(&st.take("targets").unwrap());

    // Forward.
    let logits = model.forward(&ids, batch, seq);
    let want_logits = st.take("logits").unwrap();
    eprintln!("logits: max |rust - torch| = {:.2e}", logits.value().max_abs_diff(&want_logits));
    assert_close("logits", &logits.value(), &want_logits, 1e-4, 1e-5);
    let loss = logits.cross_entropy(&targets);
    let want_loss = st.take("loss").unwrap().data()[0];
    assert!((loss.item() - want_loss).abs() < 1e-5, "loss {} vs PyTorch {}", loss.item(), want_loss);

    // Backward: every parameter's gradient.
    loss.backward();
    let mut worst_grad_diff = 0.0f32;
    for (name, param) in model.named_params() {
        let want = st.take(&format!("grad.{name}")).unwrap();
        let got = param.grad().clone().unwrap_or_else(|| panic!("{name} got no gradient"));
        worst_grad_diff = worst_grad_diff.max(got.max_abs_diff(&want));
        assert_close(&format!("grad of {name}"), &got, &want, 1e-3, 1e-5);
    }
    eprintln!("gradients: max |rust - torch| over all parameters = {worst_grad_diff:.2e}");

    // A few AdamW steps with clipping on the same batch.
    let f = |k: &str| opt_cfg[k].as_f64().unwrap() as f32;
    let params = model.params();
    let mut opt = AdamW::new(params.clone(), f("weight_decay"));
    opt.beta1 = f("beta1");
    opt.beta2 = f("beta2");
    opt.eps = f("eps");
    opt.zero_grad();
    let want_losses = st.take("adamw_losses").unwrap();
    for (step, &want) in want_losses.data().iter().enumerate() {
        let loss = model.loss(&ids, &targets, batch, seq);
        assert!((loss.item() - want).abs() < 1e-4, "AdamW step {step}: loss {} vs PyTorch {want}", loss.item());
        loss.backward();
        clip_grad_norm(&params, f("grad_clip"));
        opt.step(f("lr"));
        opt.zero_grad();
    }
}

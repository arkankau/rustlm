//! Forward and backward kernels for the GPT building blocks.
//!
//! These are *functional*: they take tensors and return tensors (plus whatever the
//! backward pass needs to remember). The training crate wraps each forward/backward
//! pair as a single node in its autograd graph; the inference program only needs the
//! forward halves.
//!
//! Shapes follow GPT-2 conventions: activations are `[B, T, C]`, the fused QKV
//! projection is `[B, T, 3C]` laid out as `[q | k | v]`, and every op that works
//! "per row" treats all leading dims as rows.

use rayon::prelude::*;

use crate::kernels::{axpy, dot};
use crate::Tensor;

/// Rows per rayon task for row-wise kernels (layer norm, softmax, ...).
const ROWS_PER_TASK: usize = 32;

// ---------------------------------------------------------------- layer norm

/// Per-row statistics saved by [`layer_norm`] for the backward pass.
#[derive(Clone, Debug)]
pub struct LayerNormCache {
    pub mean: Vec<f32>,
    pub rstd: Vec<f32>,
}

/// Normalises each row of `x` (over the last dim) then applies `weight * x + bias`.
pub fn layer_norm(x: &Tensor, weight: &Tensor, bias: &Tensor, eps: f32) -> (Tensor, LayerNormCache) {
    let c = x.last_dim();
    let rows = x.leading_dims();
    assert_eq!(weight.numel(), c, "layer_norm: weight {:?} for input {:?}", weight.shape(), x.shape());
    assert_eq!(bias.numel(), c, "layer_norm: bias {:?} for input {:?}", bias.shape(), x.shape());
    let (w, b) = (weight.data(), bias.data());
    let mut out = vec![0.0; x.numel()];
    let mut mean = vec![0.0; rows];
    let mut rstd = vec![0.0; rows];
    out.par_chunks_mut(c)
        .zip(x.data().par_chunks(c))
        .zip(mean.par_iter_mut().zip(rstd.par_iter_mut()))
        .with_min_len(ROWS_PER_TASK)
        .for_each(|((o, xr), (m, rs))| {
            let mu = xr.iter().sum::<f32>() / c as f32;
            let var = xr.iter().map(|&v| (v - mu) * (v - mu)).sum::<f32>() / c as f32;
            let r = 1.0 / (var + eps).sqrt();
            for i in 0..c {
                o[i] = (xr[i] - mu) * r * w[i] + b[i];
            }
            *m = mu;
            *rs = r;
        });
    (Tensor::new(out, x.shape()), LayerNormCache { mean, rstd })
}

/// Returns `(dx, dweight, dbias)`.
pub fn layer_norm_backward(
    dout: &Tensor,
    x: &Tensor,
    weight: &Tensor,
    cache: &LayerNormCache,
) -> (Tensor, Tensor, Tensor) {
    let c = x.last_dim();
    let w = weight.data();
    let mut dx = vec![0.0; x.numel()];
    dx.par_chunks_mut(c)
        .zip(x.data().par_chunks(c))
        .zip(dout.data().par_chunks(c))
        .zip(cache.mean.par_iter().zip(cache.rstd.par_iter()))
        .with_min_len(ROWS_PER_TASK)
        .for_each(|(((dxr, xr), dor), (&mu, &rs))| {
            // With n = normalised x and g = dout * w:
            // dx = rstd * (g - mean(g) - n * mean(g * n))
            let mut g_mean = 0.0;
            let mut gn_mean = 0.0;
            for i in 0..c {
                let n = (xr[i] - mu) * rs;
                let g = dor[i] * w[i];
                g_mean += g;
                gn_mean += g * n;
            }
            g_mean /= c as f32;
            gn_mean /= c as f32;
            for i in 0..c {
                let n = (xr[i] - mu) * rs;
                dxr[i] = rs * (dor[i] * w[i] - g_mean - n * gn_mean);
            }
        });
    let mut dw = vec![0.0; c];
    let mut db = vec![0.0; c];
    for ((xr, dor), (&mu, &rs)) in x.data().chunks(c).zip(dout.data().chunks(c)).zip(cache.mean.iter().zip(&cache.rstd))
    {
        for i in 0..c {
            dw[i] += dor[i] * (xr[i] - mu) * rs;
            db[i] += dor[i];
        }
    }
    (Tensor::new(dx, x.shape()), Tensor::new(dw, &[c]), Tensor::new(db, &[c]))
}

// ---------------------------------------------------------------------- GELU

const GELU_SCALE: f32 = 0.797_884_6; // sqrt(2 / pi)
const GELU_CUBIC: f32 = 0.044_715;

/// Elements per rayon task for elementwise kernels.
const ELEMS_PER_TASK: usize = 4096;

/// GELU, tanh approximation (what GPT-2 calls `gelu_new`):
/// `0.5 x (1 + tanh(u))` with `u = sqrt(2/pi) (x + 0.044715 x^3)`.
///
/// Computed via the identity `0.5 (1 + tanh(u)) = sigmoid(2u)`, which needs one `exp`
/// instead of a (much slower) `tanh`.
pub fn gelu(x: &Tensor) -> Tensor {
    let mut out = x.clone();
    out.data_mut().par_chunks_mut(ELEMS_PER_TASK).for_each(|chunk| {
        for v in chunk {
            let u = GELU_SCALE * (*v + GELU_CUBIC * *v * *v * *v);
            *v /= 1.0 + (-2.0 * u).exp();
        }
    });
    out
}

/// With `s = sigmoid(2u)`: `d/dx gelu = s + 2 x s (1 - s) du/dx`.
pub fn gelu_backward(dout: &Tensor, x: &Tensor) -> Tensor {
    x.assert_same_shape(dout, "gelu_backward");
    let mut dx = dout.clone();
    dx.data_mut().par_chunks_mut(ELEMS_PER_TASK).zip(x.data().par_chunks(ELEMS_PER_TASK)).for_each(
        |(d_chunk, x_chunk)| {
            for (d, &v) in d_chunk.iter_mut().zip(x_chunk) {
                let u = GELU_SCALE * (v + GELU_CUBIC * v * v * v);
                let s = 1.0 / (1.0 + (-2.0 * u).exp());
                let du = GELU_SCALE * (1.0 + 3.0 * GELU_CUBIC * v * v);
                *d *= s + 2.0 * v * s * (1.0 - s) * du;
            }
        },
    );
    dx
}

// ------------------------------------------------------------------- softmax

/// Numerically stable in-place softmax of one row.
pub fn softmax_inplace(row: &mut [f32]) {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in row.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    row.iter_mut().for_each(|v| *v *= inv);
}

/// Softmax over the last dim.
pub fn softmax(x: &Tensor) -> Tensor {
    let mut out = x.clone();
    let c = x.last_dim();
    out.data_mut().par_chunks_mut(c).with_min_len(ROWS_PER_TASK).for_each(softmax_inplace);
    out
}

// ---------------------------------------------------------- self-attention

/// Causal multi-head self-attention on a fused QKV tensor.
///
/// `qkv` is `[B, T, 3C]` (the output of the `c_attn` projection). Returns the
/// attention output `[B, T, C]` (heads concatenated, before `c_proj`) and the
/// attention probabilities `[B, n_head, T, T]`, which the backward pass needs.
pub fn causal_attention(qkv: &Tensor, n_head: usize) -> (Tensor, Tensor) {
    let (b, t, c) = qkv_dims(qkv, n_head);
    let hs = c / n_head;
    let scale = 1.0 / (hs as f32).sqrt();
    let mut out = vec![0.0; b * t * c];
    let mut att = vec![0.0; b * n_head * t * t];
    // One task per sequence in the batch; each writes a disjoint slice of out/att.
    out.par_chunks_mut(t * c).zip(att.par_chunks_mut(n_head * t * t)).zip(qkv.data().par_chunks(t * 3 * c)).for_each(
        |((out_b, att_b), qkv_b)| {
            let q = |i: usize, h: usize| &qkv_b[i * 3 * c + h * hs..][..hs];
            let k = |i: usize, h: usize| &qkv_b[i * 3 * c + c + h * hs..][..hs];
            let v = |i: usize, h: usize| &qkv_b[i * 3 * c + 2 * c + h * hs..][..hs];
            for h in 0..n_head {
                let att_h = &mut att_b[h * t * t..(h + 1) * t * t];
                for i in 0..t {
                    let row = &mut att_h[i * t..(i + 1) * t];
                    let qi = q(i, h);
                    for (j, score) in row[..=i].iter_mut().enumerate() {
                        *score = dot(qi, k(j, h)) * scale;
                    }
                    softmax_inplace(&mut row[..=i]);
                    // row[i+1..] stays zero: the causal mask.
                    let o = &mut out_b[i * c + h * hs..][..hs];
                    for (j, &p) in row[..=i].iter().enumerate() {
                        axpy(p, v(j, h), o);
                    }
                }
            }
        },
    );
    (Tensor::new(out, &[b, t, c]), Tensor::new(att, &[b, n_head, t, t]))
}

/// Gradient of [`causal_attention`] with respect to its `qkv` input.
pub fn causal_attention_backward(dout: &Tensor, qkv: &Tensor, att: &Tensor, n_head: usize) -> Tensor {
    let (b, t, c) = qkv_dims(qkv, n_head);
    assert_eq!(dout.shape(), &[b, t, c], "attention backward: dout shape");
    assert_eq!(att.shape(), &[b, n_head, t, t], "attention backward: att shape");
    let hs = c / n_head;
    let scale = 1.0 / (hs as f32).sqrt();
    let mut dqkv = vec![0.0; b * t * 3 * c];
    dqkv.par_chunks_mut(t * 3 * c)
        .zip(qkv.data().par_chunks(t * 3 * c))
        .zip(att.data().par_chunks(n_head * t * t))
        .zip(dout.data().par_chunks(t * c))
        .for_each(|(((dqkv_b, qkv_b), att_b), dout_b)| {
            let mut datt = vec![0.0; t];
            let mut dq = vec![0.0; hs];
            for h in 0..n_head {
                let (q_off, k_off, v_off) = (h * hs, c + h * hs, 2 * c + h * hs);
                for i in 0..t {
                    let att_row = &att_b[h * t * t + i * t..][..=i];
                    let do_i = &dout_b[i * c + h * hs..][..hs];
                    // out_i = sum_j att[i,j] v_j  =>  datt[i,j] = do_i . v_j,  dv_j += att[i,j] do_i
                    for j in 0..=i {
                        datt[j] = dot(do_i, &qkv_b[j * 3 * c + v_off..][..hs]);
                        axpy(att_row[j], do_i, &mut dqkv_b[j * 3 * c + v_off..][..hs]);
                    }
                    // Softmax backward: dpre[j] = att[j] * (datt[j] - sum_k att[k] datt[k]).
                    let s = dot(att_row, &datt[..=i]);
                    let q_i = &qkv_b[i * 3 * c + q_off..][..hs];
                    dq.fill(0.0);
                    for j in 0..=i {
                        let dpre = att_row[j] * (datt[j] - s) * scale;
                        // pre[i,j] = scale * q_i . k_j
                        axpy(dpre, &qkv_b[j * 3 * c + k_off..][..hs], &mut dq);
                        axpy(dpre, q_i, &mut dqkv_b[j * 3 * c + k_off..][..hs]);
                    }
                    let dq_dst = &mut dqkv_b[i * 3 * c + q_off..][..hs];
                    dq_dst.iter_mut().zip(&dq).for_each(|(d, &g)| *d += g);
                }
            }
        });
    Tensor::new(dqkv, qkv.shape())
}

fn qkv_dims(qkv: &Tensor, n_head: usize) -> (usize, usize, usize) {
    let s = qkv.shape();
    assert_eq!(s.len(), 3, "attention expects qkv shaped [B, T, 3C], got {s:?}");
    assert_eq!(s[2] % 3, 0, "attention: last dim {} is not 3*C", s[2]);
    let c = s[2] / 3;
    assert_eq!(c % n_head, 0, "attention: C={c} not divisible by n_head={n_head}");
    (s[0], s[1], c)
}

// ------------------------------------------------------------- cross-entropy

/// Mean cross-entropy between `logits` (`[..., V]`, rows flattened) and integer
/// `targets` (one per row). Returns the loss and the softmax probabilities, which
/// are exactly what the backward pass needs.
pub fn cross_entropy(logits: &Tensor, targets: &[usize]) -> (f32, Tensor) {
    let v = logits.last_dim();
    let rows = logits.leading_dims();
    assert_eq!(targets.len(), rows, "cross_entropy: {} targets for {} rows", targets.len(), rows);
    let mut probs = logits.clone();
    let total: f64 = probs
        .data_mut()
        .par_chunks_mut(v)
        .zip(targets.par_iter())
        .with_min_len(ROWS_PER_TASK)
        .map(|(row, &target)| {
            assert!(target < v, "cross_entropy: target {target} >= vocab {v}");
            // loss = logsumexp(row) - row[target], computed before row is overwritten.
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f32 = row.iter().map(|&x| (x - max).exp()).sum();
            let loss = (max + sum_exp.ln() - row[target]) as f64;
            softmax_inplace(row);
            loss
        })
        .sum();
    ((total / rows as f64) as f32, probs)
}

/// `dlogits = (probs - onehot(targets)) * dloss / rows`.
pub fn cross_entropy_backward(probs: &Tensor, targets: &[usize], dloss: f32) -> Tensor {
    let v = probs.last_dim();
    let scale = dloss / probs.leading_dims() as f32;
    let mut d = probs.clone();
    d.data_mut().par_chunks_mut(v).zip(targets.par_iter()).with_min_len(ROWS_PER_TASK).for_each(|(row, &target)| {
        row[target] -= 1.0;
        row.iter_mut().for_each(|x| *x *= scale);
    });
    d
}

// ----------------------------------------------------------------- embedding

/// Gathers rows of `table` (`[V, C]`): output `[ids.len(), C]`.
pub fn embedding(table: &Tensor, ids: &[usize]) -> Tensor {
    let (vocab, c) = table.dims2();
    let mut out = Vec::with_capacity(ids.len() * c);
    for &id in ids {
        assert!(id < vocab, "embedding: id {id} out of range for table with {vocab} rows");
        out.extend_from_slice(&table.data()[id * c..(id + 1) * c]);
    }
    Tensor::new(out, &[ids.len(), c])
}

/// Scatter-adds `dout` rows back into a `[vocab, C]` gradient table.
pub fn embedding_backward(dout: &Tensor, ids: &[usize], vocab: usize) -> Tensor {
    let c = dout.last_dim();
    let mut d = vec![0.0; vocab * c];
    for (row, &id) in dout.data().chunks(c).zip(ids) {
        d[id * c..(id + 1) * c].iter_mut().zip(row).for_each(|(a, &b)| *a += b);
    }
    Tensor::new(d, &[vocab, c])
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};

    /// Checks `analytic` against central finite differences of
    /// `L(x) = sum(f(x) * upstream)`, evaluated in f64 to limit rounding noise.
    fn check_grad(x: &Tensor, upstream: &Tensor, analytic: &Tensor, f: impl Fn(&Tensor) -> Tensor) {
        let loss =
            |t: &Tensor| -> f64 { f(t).data().iter().zip(upstream.data()).map(|(&a, &b)| a as f64 * b as f64).sum() };
        let eps = 1e-2;
        for i in 0..x.numel() {
            let mut xp = x.clone();
            xp.data_mut()[i] += eps;
            let mut xm = x.clone();
            xm.data_mut()[i] -= eps;
            let numeric = ((loss(&xp) - loss(&xm)) / (2.0 * eps as f64)) as f32;
            let got = analytic.data()[i];
            assert!(
                (numeric - got).abs() <= 2e-3 + 1e-2 * numeric.abs(),
                "grad mismatch at {i}: analytic {got} vs numeric {numeric}"
            );
        }
    }

    #[test]
    fn layer_norm_forward_normalises() {
        let mut rng = StdRng::seed_from_u64(0);
        let x = Tensor::randn(&[5, 16], 3.0, &mut rng);
        let (y, _) = layer_norm(&x, &Tensor::ones(&[16]), &Tensor::zeros(&[16]), 1e-5);
        for row in y.data().chunks(16) {
            let mean: f32 = row.iter().sum::<f32>() / 16.0;
            let var: f32 = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 16.0;
            assert!(mean.abs() < 1e-5 && (var - 1.0).abs() < 1e-3);
        }
    }

    #[test]
    fn layer_norm_grads() {
        let mut rng = StdRng::seed_from_u64(1);
        let x = Tensor::randn(&[3, 8], 1.0, &mut rng);
        let w = Tensor::randn(&[8], 1.0, &mut rng);
        let b = Tensor::randn(&[8], 1.0, &mut rng);
        let g = Tensor::randn(&[3, 8], 1.0, &mut rng);
        let (_, cache) = layer_norm(&x, &w, &b, 1e-5);
        let (dx, dw, db) = layer_norm_backward(&g, &x, &w, &cache);
        check_grad(&x, &g, &dx, |x| layer_norm(x, &w, &b, 1e-5).0);
        check_grad(&w, &g, &dw, |w| layer_norm(&x, w, &b, 1e-5).0);
        check_grad(&b, &g, &db, |b| layer_norm(&x, &w, b, 1e-5).0);
    }

    #[test]
    fn gelu_values_and_grad() {
        let x = Tensor::new(vec![-3.0, -1.0, 0.0, 0.5, 2.0], &[5]);
        let y = gelu(&x);
        // Reference values from torch.nn.functional.gelu(x, approximate="tanh").
        let expected = [-0.0036374, -0.158_808, 0.0, 0.345_714, 1.9545977];
        for (a, b) in y.data().iter().zip(expected) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        let g = Tensor::new(vec![1.0, -2.0, 0.5, 1.5, 1.0], &[5]);
        check_grad(&x, &g, &gelu_backward(&g, &x), gelu);
    }

    #[test]
    fn softmax_rows_sum_to_one() {
        let x = Tensor::new(vec![1.0, 2.0, 3.0, 1000.0, 1000.0, 1000.0], &[2, 3]);
        let p = softmax(&x);
        assert!((p.data()[..3].iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!((p.data()[3] - 1.0 / 3.0).abs() < 1e-6, "large logits stay finite");
    }

    /// Plain attention written the obvious way, as a reference.
    fn naive_attention(qkv: &Tensor, n_head: usize) -> Tensor {
        let (b, t, c3) = (qkv.shape()[0], qkv.shape()[1], qkv.shape()[2]);
        let c = c3 / 3;
        let hs = c / n_head;
        let mut out = Tensor::zeros(&[b, t, c]);
        for bi in 0..b {
            for h in 0..n_head {
                for i in 0..t {
                    let scores: Vec<f32> = (0..=i)
                        .map(|j| {
                            (0..hs)
                                .map(|d| qkv.at(&[bi, i, h * hs + d]) * qkv.at(&[bi, j, c + h * hs + d]))
                                .sum::<f32>()
                                / (hs as f32).sqrt()
                        })
                        .collect();
                    let mut p = scores.clone();
                    softmax_inplace(&mut p);
                    for d in 0..hs {
                        let val: f32 = (0..=i).map(|j| p[j] * qkv.at(&[bi, j, 2 * c + h * hs + d])).sum();
                        let idx = out.flat_index(&[bi, i, h * hs + d]);
                        out.data_mut()[idx] = val;
                    }
                }
            }
        }
        out
    }

    #[test]
    fn attention_forward_matches_naive_and_is_causal() {
        let mut rng = StdRng::seed_from_u64(2);
        let qkv = Tensor::randn(&[2, 5, 3 * 8], 1.0, &mut rng);
        let (out, att) = causal_attention(&qkv, 2);
        assert!(out.allclose(&naive_attention(&qkv, 2), 1e-5, 1e-5));
        // Future positions get zero weight and each row is a distribution.
        assert_eq!(att.at(&[1, 1, 2, 3]), 0.0);
        let row: f32 = (0..5).map(|j| att.at(&[0, 1, 4, j])).sum();
        assert!((row - 1.0).abs() < 1e-6);
        // Changing a later token must not change earlier outputs.
        let mut qkv2 = qkv.clone();
        let idx = qkv2.flat_index(&[0, 4, 3]);
        qkv2.data_mut()[idx] += 1.0;
        let (out2, _) = causal_attention(&qkv2, 2);
        for i in 0..4 {
            for d in 0..8 {
                assert_eq!(out.at(&[0, i, d]), out2.at(&[0, i, d]));
            }
        }
    }

    #[test]
    fn attention_grads() {
        let mut rng = StdRng::seed_from_u64(3);
        let qkv = Tensor::randn(&[2, 4, 3 * 6], 1.0, &mut rng);
        let g = Tensor::randn(&[2, 4, 6], 1.0, &mut rng);
        let (_, att) = causal_attention(&qkv, 3);
        let dqkv = causal_attention_backward(&g, &qkv, &att, 3);
        check_grad(&qkv, &g, &dqkv, |x| causal_attention(x, 3).0);
    }

    #[test]
    fn cross_entropy_value_and_grad() {
        // Uniform logits => loss = ln(V).
        let (loss, _) = cross_entropy(&Tensor::zeros(&[3, 4]), &[0, 1, 3]);
        assert!((loss - 4f32.ln()).abs() < 1e-6);

        let mut rng = StdRng::seed_from_u64(4);
        let logits = Tensor::randn(&[3, 5], 2.0, &mut rng);
        let targets = [4, 0, 2];
        let (_, probs) = cross_entropy(&logits, &targets);
        let dlogits = cross_entropy_backward(&probs, &targets, 1.0);
        let one = Tensor::scalar(1.0);
        check_grad(&logits, &one, &dlogits, |l| Tensor::scalar(cross_entropy(l, &targets).0));
    }

    #[test]
    fn embedding_gather_and_scatter() {
        let table = Tensor::new((0..6).map(|x| x as f32).collect(), &[3, 2]);
        let out = embedding(&table, &[2, 0, 2]);
        assert_eq!(out.data(), &[4., 5., 0., 1., 4., 5.]);
        let d = embedding_backward(&Tensor::ones(&[3, 2]), &[2, 0, 2], 3);
        assert_eq!(d.data(), &[1., 1., 0., 0., 2., 2.]);
    }
}

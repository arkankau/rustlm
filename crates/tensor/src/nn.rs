//! forward and backward kernels for the gpt layers, row-wise ops treat leading dims as rows

use rayon::prelude::*;

use crate::{
    kernels::{axpy, dot},
    Tensor,
};

const ROWS_PER_TASK: usize = 32;

#[derive(Clone, Debug)]
pub struct LayerNormCache {
    pub mean: Vec<f32>,
    pub rstd: Vec<f32>,
}

/// layer norm over the last dim, also returns the per-row stats for backward
pub fn layer_norm(
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f32,
) -> (Tensor, LayerNormCache) {
    let c = x.last_dim();
    let rows = x.leading_dims();
    assert_eq!(
        weight.numel(),
        c,
        "layer_norm: weight {:?} for input {:?}",
        weight.shape(),
        x.shape()
    );
    assert_eq!(
        bias.numel(),
        c,
        "layer_norm: bias {:?} for input {:?}",
        bias.shape(),
        x.shape()
    );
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

/// returns (dx, dweight, dbias)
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
            // dx = rstd * (g - mean(g) - n * mean(g * n)), n = normalized x, g = dout * w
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
    for ((xr, dor), (&mu, &rs)) in x
        .data()
        .chunks(c)
        .zip(dout.data().chunks(c))
        .zip(cache.mean.iter().zip(&cache.rstd))
    {
        for i in 0..c {
            dw[i] += dor[i] * (xr[i] - mu) * rs;
            db[i] += dor[i];
        }
    }
    (
        Tensor::new(dx, x.shape()),
        Tensor::new(dw, &[c]),
        Tensor::new(db, &[c]),
    )
}

const GELU_SCALE: f32 = 0.797_884_6; // sqrt(2 / pi)
const GELU_CUBIC: f32 = 0.044_715;

const ELEMS_PER_TASK: usize = 4096;

/// tanh gelu (gpt-2's gelu_new), written as x * sigmoid(2u) since exp is faster than tanh
pub fn gelu(x: &Tensor) -> Tensor {
    let mut out = x.clone();
    out.data_mut()
        .par_chunks_mut(ELEMS_PER_TASK)
        .for_each(|chunk| {
            for v in chunk {
                let u = GELU_SCALE * (*v + GELU_CUBIC * *v * *v * *v);
                *v /= 1.0 + (-2.0 * u).exp();
            }
        });
    out
}

pub fn gelu_backward(dout: &Tensor, x: &Tensor) -> Tensor {
    x.assert_same_shape(dout, "gelu_backward");
    let mut dx = dout.clone();
    dx.data_mut()
        .par_chunks_mut(ELEMS_PER_TASK)
        .zip(x.data().par_chunks(ELEMS_PER_TASK))
        .for_each(|(d_chunk, x_chunk)| {
            for (d, &v) in d_chunk.iter_mut().zip(x_chunk) {
                let u = GELU_SCALE * (v + GELU_CUBIC * v * v * v);
                let s = 1.0 / (1.0 + (-2.0 * u).exp());
                let du = GELU_SCALE * (1.0 + 3.0 * GELU_CUBIC * v * v);
                *d *= s + 2.0 * v * s * (1.0 - s) * du;
            }
        });
    dx
}

/// subtracts the max first so exp can't overflow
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

pub fn softmax(x: &Tensor) -> Tensor {
    let mut out = x.clone();
    let c = x.last_dim();
    out.data_mut()
        .par_chunks_mut(c)
        .with_min_len(ROWS_PER_TASK)
        .for_each(softmax_inplace);
    out
}

/// qkv [B, T, 3C] -> (out [B, T, C], probs [B, n_head, T, T])
pub fn causal_attention(qkv: &Tensor, n_head: usize) -> (Tensor, Tensor) {
    let (b, t, c) = qkv_dims(qkv, n_head);
    let hs = c / n_head;
    let scale = 1.0 / (hs as f32).sqrt();
    let mut out = vec![0.0; b * t * c];
    let mut att = vec![0.0; b * n_head * t * t];
    out.par_chunks_mut(t * c)
        .zip(att.par_chunks_mut(n_head * t * t))
        .zip(qkv.data().par_chunks(t * 3 * c))
        .for_each(|((out_b, att_b), qkv_b)| {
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
                    // row[i+1..] stays zero, that's the causal mask
                    let o = &mut out_b[i * c + h * hs..][..hs];
                    for (j, &p) in row[..=i].iter().enumerate() {
                        axpy(p, v(j, h), o);
                    }
                }
            }
        });
    (
        Tensor::new(out, &[b, t, c]),
        Tensor::new(att, &[b, n_head, t, t]),
    )
}

/// returns dqkv
pub fn causal_attention_backward(
    dout: &Tensor,
    qkv: &Tensor,
    att: &Tensor,
    n_head: usize,
) -> Tensor {
    let (b, t, c) = qkv_dims(qkv, n_head);
    assert_eq!(dout.shape(), &[b, t, c], "attention backward: dout shape");
    assert_eq!(
        att.shape(),
        &[b, n_head, t, t],
        "attention backward: att shape"
    );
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
                    for j in 0..=i {
                        datt[j] = dot(do_i, &qkv_b[j * 3 * c + v_off..][..hs]);
                        axpy(att_row[j], do_i, &mut dqkv_b[j * 3 * c + v_off..][..hs]);
                    }
                    // softmax backward: dpre[j] = att[j] * (datt[j] - sum_k att[k] * datt[k])
                    let s = dot(att_row, &datt[..=i]);
                    let q_i = &qkv_b[i * 3 * c + q_off..][..hs];
                    dq.fill(0.0);
                    for j in 0..=i {
                        let dpre = att_row[j] * (datt[j] - s) * scale;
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
    assert_eq!(
        s.len(),
        3,
        "attention expects qkv shaped [B, T, 3C], got {s:?}"
    );
    assert_eq!(s[2] % 3, 0, "attention: last dim {} is not 3*C", s[2]);
    let c = s[2] / 3;
    assert_eq!(
        c % n_head,
        0,
        "attention: C={c} not divisible by n_head={n_head}"
    );
    (s[0], s[1], c)
}

/// attention for inference with a kv cache: q [n, C] holds the queries of the n newest
/// positions, k and v [L, C] hold the keys/values of every position so far (the new ones
/// included). query i sits at position offset + i, so it sees keys 0..=offset + i
pub fn attention_cached(q: &Tensor, k: &[f32], v: &[f32], n_head: usize, offset: usize) -> Tensor {
    let (n, c) = q.dims2();
    assert_eq!(
        c % n_head,
        0,
        "attention_cached: C={c} not divisible by n_head={n_head}"
    );
    assert!(
        k.len() == v.len() && k.len().is_multiple_of(c),
        "attention_cached: k ({}) and v ({}) must both be [L, {c}]",
        k.len(),
        v.len()
    );
    let len = k.len() / c;
    assert!(
        offset + n <= len,
        "attention_cached: {n} queries at offset {offset} but only {len} cached keys"
    );
    let hs = c / n_head;
    let scale = 1.0 / (hs as f32).sqrt();
    let mut out = vec![0.0; n * c];
    // one task per (query, head): heads are contiguous hs-wide slices of each row, so
    // decoding a single token still spreads over n_head threads
    out.par_chunks_mut(hs)
        .zip(q.data().par_chunks(hs))
        .enumerate()
        .for_each(|(task, (o, qh))| {
            let (i, h) = (task / n_head, task % n_head);
            let mut scores: Vec<f32> = (0..=offset + i)
                .map(|j| dot(qh, &k[j * c + h * hs..][..hs]) * scale)
                .collect();
            softmax_inplace(&mut scores);
            for (j, &p) in scores.iter().enumerate() {
                axpy(p, &v[j * c + h * hs..][..hs], o);
            }
        });
    Tensor::new(out, &[n, c])
}

/// mean cross entropy of logits [..., V], one target per row, also returns probs for backward
pub fn cross_entropy(logits: &Tensor, targets: &[usize]) -> (f32, Tensor) {
    let v = logits.last_dim();
    let rows = logits.leading_dims();
    assert_eq!(
        targets.len(),
        rows,
        "cross_entropy: {} targets for {} rows",
        targets.len(),
        rows
    );
    let mut probs = logits.clone();
    let total: f64 = probs
        .data_mut()
        .par_chunks_mut(v)
        .zip(targets.par_iter())
        .with_min_len(ROWS_PER_TASK)
        .map(|(row, &target)| {
            assert!(target < v, "cross_entropy: target {target} >= vocab {v}");
            // logsumexp(row) - row[target]
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f32 = row.iter().map(|&x| (x - max).exp()).sum();
            let loss = (max + sum_exp.ln() - row[target]) as f64;
            softmax_inplace(row);
            loss
        })
        .sum();
    ((total / rows as f64) as f32, probs)
}

pub fn cross_entropy_backward(probs: &Tensor, targets: &[usize], dloss: f32) -> Tensor {
    let v = probs.last_dim();
    let scale = dloss / probs.leading_dims() as f32;
    let mut d = probs.clone();
    d.data_mut()
        .par_chunks_mut(v)
        .zip(targets.par_iter())
        .with_min_len(ROWS_PER_TASK)
        .for_each(|(row, &target)| {
            row[target] -= 1.0;
            row.iter_mut().for_each(|x| *x *= scale);
        });
    d
}

/// table [V, C] -> [ids.len(), C]
pub fn embedding(table: &Tensor, ids: &[usize]) -> Tensor {
    let (vocab, c) = table.dims2();
    let mut out = Vec::with_capacity(ids.len() * c);
    for &id in ids {
        assert!(
            id < vocab,
            "embedding: id {id} out of range for table with {vocab} rows"
        );
        out.extend_from_slice(&table.data()[id * c..(id + 1) * c]);
    }
    Tensor::new(out, &[ids.len(), c])
}

pub fn embedding_backward(dout: &Tensor, ids: &[usize], vocab: usize) -> Tensor {
    let c = dout.last_dim();
    let mut d = vec![0.0; vocab * c];
    for (row, &id) in dout.data().chunks(c).zip(ids) {
        d[id * c..(id + 1) * c]
            .iter_mut()
            .zip(row)
            .for_each(|(a, &b)| *a += b);
    }
    Tensor::new(d, &[vocab, c])
}

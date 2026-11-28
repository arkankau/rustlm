use std::fmt;

use rand::Rng;

use crate::kernels;

/// An owned, contiguous, row-major n-dimensional array of `f32`.
///
/// There are deliberately no strides or views: every op produces a fresh contiguous
/// buffer. That keeps all the kernels simple slice loops that LLVM can vectorise.
#[derive(Clone, PartialEq)]
pub struct Tensor {
    data: Vec<f32>,
    shape: Vec<usize>,
}

impl Tensor {
    /// Wraps `data` with the given shape. Panics if the sizes disagree.
    pub fn new(data: Vec<f32>, shape: &[usize]) -> Self {
        let numel: usize = shape.iter().product();
        assert_eq!(
            data.len(),
            numel,
            "Tensor::new: data has {} elements but shape {:?} needs {}",
            data.len(),
            shape,
            numel
        );
        Tensor { data, shape: shape.to_vec() }
    }

    pub fn full(shape: &[usize], value: f32) -> Self {
        Tensor::new(vec![value; shape.iter().product()], shape)
    }

    pub fn zeros(shape: &[usize]) -> Self {
        Tensor::full(shape, 0.0)
    }

    pub fn ones(shape: &[usize]) -> Self {
        Tensor::full(shape, 1.0)
    }

    /// A 0-dimensional tensor holding one value.
    pub fn scalar(value: f32) -> Self {
        Tensor::new(vec![value], &[])
    }

    /// Builds a tensor by calling `f` with each flat index.
    pub fn from_fn(shape: &[usize], f: impl FnMut(usize) -> f32) -> Self {
        let numel = shape.iter().product();
        Tensor::new((0..numel).map(f).collect(), shape)
    }

    /// Samples from N(0, std^2) using the Box-Muller transform.
    pub fn randn(shape: &[usize], std: f32, rng: &mut impl Rng) -> Self {
        let numel: usize = shape.iter().product();
        let mut data = Vec::with_capacity(numel + 1);
        while data.len() < numel {
            // u1 in (0, 1] so ln(u1) is finite.
            let u1: f32 = 1.0 - rng.gen::<f32>();
            let u2: f32 = rng.gen::<f32>();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f32::consts::PI * u2;
            data.push(std * r * theta.cos());
            data.push(std * r * theta.sin());
        }
        data.truncate(numel);
        Tensor::new(data, shape)
    }

    /// Samples uniformly from `[low, high)`.
    pub fn rand_uniform(shape: &[usize], low: f32, high: f32, rng: &mut impl Rng) -> Self {
        Tensor::from_fn(shape, |_| rng.gen_range(low..high))
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }

    pub fn data(&self) -> &[f32] {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    pub fn into_data(self) -> Vec<f32> {
        self.data
    }

    /// Size of the last dimension (1 for a scalar).
    pub fn last_dim(&self) -> usize {
        self.shape.last().copied().unwrap_or(1)
    }

    /// Product of all dimensions except the last, i.e. the number of "rows" when the
    /// tensor is viewed as a `[rows, last_dim]` matrix.
    pub fn leading_dims(&self) -> usize {
        self.numel() / self.last_dim().max(1)
    }

    /// Returns `(rows, cols)` for a 2-D tensor.
    pub fn dims2(&self) -> (usize, usize) {
        assert_eq!(self.ndim(), 2, "expected a 2-D tensor, got shape {:?}", self.shape);
        (self.shape[0], self.shape[1])
    }

    /// Same data, new shape. Panics if the element counts differ.
    pub fn reshape(self, shape: &[usize]) -> Self {
        Tensor::new(self.data, shape)
    }

    /// The single value of a one-element tensor.
    pub fn item(&self) -> f32 {
        assert_eq!(self.numel(), 1, "item() on tensor with shape {:?}", self.shape);
        self.data[0]
    }

    /// Element at a multi-dimensional index.
    pub fn at(&self, index: &[usize]) -> f32 {
        self.data[self.flat_index(index)]
    }

    pub fn flat_index(&self, index: &[usize]) -> usize {
        assert_eq!(index.len(), self.ndim(), "index {:?} for shape {:?}", index, self.shape);
        index.iter().zip(&self.shape).fold(0, |acc, (&i, &d)| {
            assert!(i < d, "index {:?} out of bounds for shape {:?}", index, self.shape);
            acc * d + i
        })
    }

    pub fn map(&self, f: impl Fn(f32) -> f32) -> Tensor {
        Tensor { data: self.data.iter().map(|&x| f(x)).collect(), shape: self.shape.clone() }
    }

    pub fn map_inplace(&mut self, f: impl Fn(f32) -> f32) {
        self.data.iter_mut().for_each(|x| *x = f(*x));
    }

    /// Elementwise combination of two same-shaped tensors.
    pub fn zip_map(&self, other: &Tensor, f: impl Fn(f32, f32) -> f32) -> Tensor {
        self.assert_same_shape(other, "zip_map");
        let data = self.data.iter().zip(&other.data).map(|(&a, &b)| f(a, b)).collect();
        Tensor { data, shape: self.shape.clone() }
    }

    pub fn zip_map_inplace(&mut self, other: &Tensor, f: impl Fn(f32, f32) -> f32) {
        self.assert_same_shape(other, "zip_map_inplace");
        self.data.iter_mut().zip(&other.data).for_each(|(a, &b)| *a = f(*a, b));
    }

    /// `self += alpha * other`
    pub fn axpy(&mut self, alpha: f32, other: &Tensor) {
        self.zip_map_inplace(other, |a, b| a + alpha * b);
    }

    pub(crate) fn assert_same_shape(&self, other: &Tensor, op: &str) {
        assert_eq!(self.shape, other.shape, "{op}: shape mismatch {:?} vs {:?}", self.shape, other.shape);
    }

    /// Sum of all elements (accumulated in f64 for accuracy).
    pub fn sum(&self) -> f32 {
        self.data.iter().map(|&x| x as f64).sum::<f64>() as f32
    }

    pub fn mean(&self) -> f32 {
        self.sum() / self.numel() as f32
    }

    /// Sum of squares (accumulated in f64), e.g. for gradient-norm clipping.
    pub fn sum_sq(&self) -> f64 {
        self.data.iter().map(|&x| (x as f64) * (x as f64)).sum()
    }

    pub fn max(&self) -> f32 {
        self.data.iter().copied().fold(f32::NEG_INFINITY, f32::max)
    }

    pub fn argmax(&self) -> usize {
        let mut best = 0;
        for (i, &x) in self.data.iter().enumerate() {
            if x > self.data[best] {
                best = i;
            }
        }
        best
    }

    /// Largest absolute elementwise difference; handy in tests.
    pub fn max_abs_diff(&self, other: &Tensor) -> f32 {
        self.assert_same_shape(other, "max_abs_diff");
        self.data.iter().zip(&other.data).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
    }

    /// `|a - b| <= atol + rtol * |b|` for every element.
    pub fn allclose(&self, other: &Tensor, rtol: f32, atol: f32) -> bool {
        self.shape == other.shape
            && self.data.iter().zip(&other.data).all(|(a, b)| (a - b).abs() <= atol + rtol * b.abs())
    }

    /// 2-D transpose.
    pub fn transpose(&self) -> Tensor {
        let (m, n) = self.dims2();
        let mut out = vec![0.0; m * n];
        kernels::transpose(&self.data, &mut out, m, n);
        Tensor::new(out, &[n, m])
    }

    /// Matrix product. `self` is viewed as `[rows, k]` (all leading dims flattened),
    /// `other` must be `[k, n]`; the result keeps `self`'s leading dims: `[..., n]`.
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        let (k2, n) = other.dims2();
        let k = self.last_dim();
        assert_eq!(k, k2, "matmul: {:?} @ {:?}", self.shape, other.shape);
        let m = self.leading_dims();
        let mut out = vec![0.0; m * n];
        kernels::matmul(&self.data, &other.data, &mut out, m, k, n);
        let mut shape = self.shape.clone();
        *shape.last_mut().unwrap() = n;
        Tensor::new(out, &shape)
    }

    /// `self @ other^T` with `other` shaped `[n, k]`. Used for the tied LM head
    /// (`x @ wte^T`) and for backprop through a matmul.
    pub fn matmul_nt(&self, other: &Tensor) -> Tensor {
        let (n, k2) = other.dims2();
        let k = self.last_dim();
        assert_eq!(k, k2, "matmul_nt: {:?} @ {:?}^T", self.shape, other.shape);
        let m = self.leading_dims();
        let mut out = vec![0.0; m * n];
        kernels::matmul_nt(&self.data, &other.data, &mut out, m, k, n);
        let mut shape = self.shape.clone();
        *shape.last_mut().unwrap() = n;
        Tensor::new(out, &shape)
    }

    /// `self^T @ other` where both are viewed as matrices with the same number of rows:
    /// `self` is `[k, m]`, `other` is `[k, n]`, result `[m, n]`. This is the weight
    /// gradient of a linear layer (`x^T @ dy`).
    pub fn matmul_tn(&self, other: &Tensor) -> Tensor {
        let (k, m) = (self.leading_dims(), self.last_dim());
        let (k2, n) = (other.leading_dims(), other.last_dim());
        assert_eq!(k, k2, "matmul_tn: {:?}^T @ {:?}", self.shape, other.shape);
        let mut out = vec![0.0; m * n];
        kernels::matmul_tn(&self.data, &other.data, &mut out, k, m, n);
        Tensor::new(out, &[m, n])
    }

    /// Adds a `[n]` vector to every row of a `[..., n]` tensor (bias add).
    pub fn add_row(&self, row: &Tensor) -> Tensor {
        let n = self.last_dim();
        assert_eq!(row.numel(), n, "add_row: {:?} + {:?}", self.shape, row.shape);
        let mut out = self.clone();
        for chunk in out.data.chunks_mut(n) {
            chunk.iter_mut().zip(&row.data).for_each(|(a, &b)| *a += b);
        }
        out
    }

    /// Sums over all leading dims: `[..., n] -> [n]` (bias gradient).
    pub fn sum_rows(&self) -> Tensor {
        let n = self.last_dim();
        let mut out = vec![0.0; n];
        for chunk in self.data.chunks(n) {
            out.iter_mut().zip(chunk).for_each(|(a, &b)| *a += b);
        }
        Tensor::new(out, &[n])
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const SHOW: usize = 8;
        write!(f, "Tensor(shape={:?}, data=[", self.shape)?;
        for (i, x) in self.data.iter().take(SHOW).enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{x:.4}")?;
        }
        if self.numel() > SHOW {
            write!(f, ", ... ({} total)", self.numel())?;
        }
        write!(f, "])")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};

    fn naive_matmul(a: &Tensor, b: &Tensor) -> Tensor {
        let (m, k) = a.dims2();
        let (_, n) = b.dims2();
        Tensor::from_fn(&[m, n], |idx| {
            let (i, j) = (idx / n, idx % n);
            (0..k).map(|p| a.at(&[i, p]) * b.at(&[p, j])).sum()
        })
    }

    #[test]
    fn construction_and_indexing() {
        let t = Tensor::new((0..6).map(|x| x as f32).collect(), &[2, 3]);
        assert_eq!(t.shape(), &[2, 3]);
        assert_eq!(t.at(&[1, 2]), 5.0);
        assert_eq!(t.leading_dims(), 2);
        assert_eq!(t.last_dim(), 3);
        assert_eq!(Tensor::scalar(3.0).item(), 3.0);
    }

    #[test]
    #[should_panic(expected = "needs 6")]
    fn new_rejects_bad_shape() {
        Tensor::new(vec![1.0; 5], &[2, 3]);
    }

    #[test]
    fn transpose_roundtrip() {
        let mut rng = StdRng::seed_from_u64(0);
        let t = Tensor::randn(&[7, 13], 1.0, &mut rng);
        let tt = t.transpose();
        assert_eq!(tt.shape(), &[13, 7]);
        assert_eq!(tt.at(&[4, 2]), t.at(&[2, 4]));
        assert_eq!(tt.transpose(), t);
    }

    #[test]
    fn matmul_matches_naive_for_awkward_sizes() {
        let mut rng = StdRng::seed_from_u64(1);
        // Sizes chosen to hit the full micro-kernel tiles as well as every edge case.
        for &(m, k, n) in &[(1, 1, 1), (3, 5, 7), (4, 16, 16), (9, 33, 47), (64, 128, 96), (130, 70, 200)] {
            let a = Tensor::randn(&[m, k], 1.0, &mut rng);
            let b = Tensor::randn(&[k, n], 1.0, &mut rng);
            let expected = naive_matmul(&a, &b);
            assert!(a.matmul(&b).allclose(&expected, 1e-4, 1e-4), "matmul {m}x{k}x{n}");
            assert!(a.matmul_nt(&b.transpose()).allclose(&expected, 1e-4, 1e-4), "matmul_nt {m}x{k}x{n}");
            assert!(a.transpose().matmul_tn(&b).allclose(&expected, 1e-4, 1e-4), "matmul_tn {m}x{k}x{n}");
        }
    }

    #[test]
    fn matmul_flattens_leading_dims() {
        let mut rng = StdRng::seed_from_u64(2);
        let a = Tensor::randn(&[2, 3, 4], 1.0, &mut rng);
        let b = Tensor::randn(&[4, 5], 1.0, &mut rng);
        let out = a.matmul(&b);
        assert_eq!(out.shape(), &[2, 3, 5]);
        let flat = a.clone().reshape(&[6, 4]).matmul(&b);
        assert_eq!(out.data(), flat.data());
    }

    #[test]
    fn bias_helpers() {
        let x = Tensor::new(vec![1., 2., 3., 4., 5., 6.], &[2, 3]);
        let b = Tensor::new(vec![10., 20., 30.], &[3]);
        assert_eq!(x.add_row(&b).data(), &[11., 22., 33., 14., 25., 36.]);
        assert_eq!(x.sum_rows().data(), &[5., 7., 9.]);
    }

    #[test]
    fn randn_has_right_moments() {
        let mut rng = StdRng::seed_from_u64(3);
        let t = Tensor::randn(&[100_000], 2.0, &mut rng);
        let mean = t.mean();
        let var = t.map(|x| (x - mean) * (x - mean)).mean();
        assert!(mean.abs() < 0.03, "mean {mean}");
        assert!((var.sqrt() - 2.0).abs() < 0.03, "std {}", var.sqrt());
    }
}

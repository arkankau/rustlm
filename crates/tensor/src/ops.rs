//! Operator overloading for [`Tensor`].
//!
//! Every binary op needs impls for each owned/borrowed combination plus the
//! scalar and compound-assignment forms. That is ~8 near-identical impls per
//! operator, so a declarative macro generates them all.
//!
//! Tensor-tensor ops require identical shapes (no implicit broadcasting; use
//! [`Tensor::add_row`] for bias adds). Ops that consume an owned tensor reuse its
//! buffer instead of allocating.

use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::Tensor;

macro_rules! impl_binary_op {
    ($Op:ident, $op:ident, $OpAssign:ident, $op_assign:ident, $sym:tt) => {
        // &Tensor op &Tensor -> new tensor
        impl $Op<&Tensor> for &Tensor {
            type Output = Tensor;
            fn $op(self, rhs: &Tensor) -> Tensor {
                self.zip_map(rhs, |a, b| a $sym b)
            }
        }
        // Tensor op &Tensor -> reuses lhs buffer
        impl $Op<&Tensor> for Tensor {
            type Output = Tensor;
            fn $op(mut self, rhs: &Tensor) -> Tensor {
                self.zip_map_inplace(rhs, |a, b| a $sym b);
                self
            }
        }
        impl $Op<Tensor> for Tensor {
            type Output = Tensor;
            fn $op(self, rhs: Tensor) -> Tensor {
                self $sym &rhs
            }
        }
        impl $Op<Tensor> for &Tensor {
            type Output = Tensor;
            fn $op(self, rhs: Tensor) -> Tensor {
                self $sym &rhs
            }
        }
        // Scalar on the right.
        impl $Op<f32> for &Tensor {
            type Output = Tensor;
            fn $op(self, rhs: f32) -> Tensor {
                self.map(|a| a $sym rhs)
            }
        }
        impl $Op<f32> for Tensor {
            type Output = Tensor;
            fn $op(mut self, rhs: f32) -> Tensor {
                self.map_inplace(|a| a $sym rhs);
                self
            }
        }
        // Compound assignment.
        impl $OpAssign<&Tensor> for Tensor {
            fn $op_assign(&mut self, rhs: &Tensor) {
                self.zip_map_inplace(rhs, |a, b| a $sym b);
            }
        }
        impl $OpAssign<Tensor> for Tensor {
            fn $op_assign(&mut self, rhs: Tensor) {
                self.zip_map_inplace(&rhs, |a, b| a $sym b);
            }
        }
        impl $OpAssign<f32> for Tensor {
            fn $op_assign(&mut self, rhs: f32) {
                self.map_inplace(|a| a $sym rhs);
            }
        }
    };
}

impl_binary_op!(Add, add, AddAssign, add_assign, +);
impl_binary_op!(Sub, sub, SubAssign, sub_assign, -);
impl_binary_op!(Mul, mul, MulAssign, mul_assign, *);
impl_binary_op!(Div, div, DivAssign, div_assign, /);

/// Scalar on the left (`2.0 * &t`). Only the commutative ops make sense here.
macro_rules! impl_scalar_lhs {
    ($Op:ident, $op:ident) => {
        impl $Op<&Tensor> for f32 {
            type Output = Tensor;
            fn $op(self, rhs: &Tensor) -> Tensor {
                rhs.$op(self)
            }
        }
        impl $Op<Tensor> for f32 {
            type Output = Tensor;
            fn $op(self, rhs: Tensor) -> Tensor {
                rhs.$op(self)
            }
        }
    };
}

impl_scalar_lhs!(Add, add);
impl_scalar_lhs!(Mul, mul);

impl Neg for &Tensor {
    type Output = Tensor;
    fn neg(self) -> Tensor {
        self.map(|a| -a)
    }
}

impl Neg for Tensor {
    type Output = Tensor;
    fn neg(mut self) -> Tensor {
        self.map_inplace(|a| -a);
        self
    }
}

#[cfg(test)]
mod tests {
    use crate::Tensor;

    fn t(v: &[f32]) -> Tensor {
        Tensor::new(v.to_vec(), &[v.len()])
    }

    #[test]
    fn elementwise_ops_all_forms() {
        let a = t(&[1., 2., 3.]);
        let b = t(&[4., 5., 6.]);
        assert_eq!((&a + &b).data(), &[5., 7., 9.]);
        assert_eq!((&b - &a).data(), &[3., 3., 3.]);
        assert_eq!((&a * &b).data(), &[4., 10., 18.]);
        assert_eq!((&b / &a).data(), &[4., 2.5, 2.]);
        assert_eq!((a.clone() + b.clone()).data(), &[5., 7., 9.]);
        assert_eq!((a.clone() * &b).data(), &[4., 10., 18.]);
        assert_eq!((&a - b.clone()).data(), &[-3., -3., -3.]);
    }

    #[test]
    fn scalar_and_assign_ops() {
        let a = t(&[1., 2., 3.]);
        assert_eq!((&a * 2.0).data(), &[2., 4., 6.]);
        assert_eq!((2.0 * &a).data(), &[2., 4., 6.]);
        assert_eq!((1.0 + a.clone()).data(), &[2., 3., 4.]);
        assert_eq!((-&a).data(), &[-1., -2., -3.]);
        let mut c = a.clone();
        c += &a;
        c *= 3.0;
        c -= 1.0;
        assert_eq!(c.data(), &[5., 11., 17.]);
    }

    #[test]
    #[should_panic(expected = "shape mismatch")]
    fn mismatched_shapes_panic() {
        let _ = &t(&[1., 2.]) + &t(&[1., 2., 3.]);
    }
}

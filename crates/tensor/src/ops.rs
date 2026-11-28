//! operators for tensor, no broadcasting, owned left sides reuse their buffer

use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::Tensor;

// every owned/borrowed combo of tensor op tensor and tensor op f32

macro_rules! impl_binary_op {
    ($Op:ident, $op:ident, $OpAssign:ident, $op_assign:ident, $sym:tt) => {
        impl $Op<&Tensor> for &Tensor {
            type Output = Tensor;
            fn $op(self, rhs: &Tensor) -> Tensor {
                self.zip_map(rhs, |a, b| a $sym b)
            }
        }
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

// f32 on the left (2.0 * &t), only for the commutative ops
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
    type Output = Self;
    fn neg(mut self) -> Self {
        self.map_inplace(|a| -a);
        self
    }
}

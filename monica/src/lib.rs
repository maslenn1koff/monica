#![cfg_attr(not(feature = "std"), no_std)]
#![allow(unsafe_op_in_unsafe_fn, clippy::too_many_arguments)]

pub mod nano;
pub use katar::SimdContext;

#[cfg(test)]
mod tests;

pub(crate) mod dependencies {
    use katar::prelude::*;
    use paste::paste;

    macro_rules! define_scale_c {
        ($ty:ident, $kernel:ident) => {
            paste! {
                struct $kernel {
                    c: *mut $ty,
                    m: usize,
                    n: usize,
                    ldc: usize,
                    beta: $ty,
                }

                impl SimdOp for $kernel {
                    type Result = ();

                    #[inline(always)]
                    fn call<S: Simd>(self, simd: S) {
                        if self.beta == 1.0 {
                            return;
                        }

                        if self.beta == 0.0 {
                            let zero = simd.[<splat_ $ty>](0.0);

                            for i in 0..self.m {
                                let row = unsafe { self.c.add(i * self.ldc) };
                                let mut j = 0;

                                while j + S::[<$ty _lanes>] <= self.n {
                                    unsafe { simd.[<store_unchecked_raw_ptr_ $ty>](row.add(j), zero) };
                                    j += S::[<$ty _lanes>];
                                }

                                while j < self.n {
                                    unsafe { *row.add(j) = 0.0 };
                                    j += 1;
                                }
                            }
                        } else {
                            let beta = simd.[<splat_ $ty>](self.beta);

                            for i in 0..self.m {
                                let row = unsafe { self.c.add(i * self.ldc) };
                                let mut j = 0;

                                while j + S::[<$ty _lanes>] <= self.n {
                                    let ptr = unsafe { row.add(j) };
                                    let value = unsafe { simd.[<load_unchecked_raw_ptr_ $ty>](ptr) };
                                    unsafe { simd.[<store_unchecked_raw_ptr_ $ty>](ptr, simd.[<mul_ $ty>](value, beta)) };
                                    j += S::[<$ty _lanes>];
                                }

                                while j < self.n {
                                    unsafe { *row.add(j) *= self.beta };
                                    j += 1;
                                }
                            }
                        }
                    }
                }

                pub(crate) unsafe fn [<scale_c_ $ty>](ctx: SimdContext, c: *mut $ty, m: usize, n: usize, ldc: usize, beta: $ty) {
                    if m == 0 || n == 0 || beta == 1.0 {
                        return;
                    }

                    ctx.dispatch($kernel { c, m, n, ldc, beta });
                }
            }
        };
    }

    define_scale_c!(f32, ScaleCF32);
    define_scale_c!(f64, ScaleCF64);
}

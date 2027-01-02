use katar::prelude::*;
use paste::paste;

macro_rules! dispatch_microkernel_full {
    ($self:expr, $simd:expr, $mr:expr, $nrv:expr, $a:expr, $b:expr, $c:expr, $k:expr, $beta:expr) => {
        match $mr {
            1 => $self.microkernel_full::<1, $nrv, _>($simd, $a, $b, $c, $k, $beta),
            2 => $self.microkernel_full::<2, $nrv, _>($simd, $a, $b, $c, $k, $beta),
            3 => $self.microkernel_full::<3, $nrv, _>($simd, $a, $b, $c, $k, $beta),
            4 => $self.microkernel_full::<4, $nrv, _>($simd, $a, $b, $c, $k, $beta),
            5 => $self.microkernel_full::<5, $nrv, _>($simd, $a, $b, $c, $k, $beta),
            6 => $self.microkernel_full::<6, $nrv, _>($simd, $a, $b, $c, $k, $beta),
            7 => $self.microkernel_full::<7, $nrv, _>($simd, $a, $b, $c, $k, $beta),
            8 => $self.microkernel_full::<8, $nrv, _>($simd, $a, $b, $c, $k, $beta),
            9 => $self.microkernel_full::<9, $nrv, _>($simd, $a, $b, $c, $k, $beta),
            10 => $self.microkernel_full::<10, $nrv, _>($simd, $a, $b, $c, $k, $beta),
            11 => $self.microkernel_full::<11, $nrv, _>($simd, $a, $b, $c, $k, $beta),
            12 => $self.microkernel_full::<12, $nrv, _>($simd, $a, $b, $c, $k, $beta),
            13 => $self.microkernel_full::<13, $nrv, _>($simd, $a, $b, $c, $k, $beta),
            14 => $self.microkernel_full::<14, $nrv, _>($simd, $a, $b, $c, $k, $beta),
            15 => $self.microkernel_full::<15, $nrv, _>($simd, $a, $b, $c, $k, $beta),
            _ => $self.microkernel_full::<16, $nrv, _>($simd, $a, $b, $c, $k, $beta),
        }
    };
}

macro_rules! dispatch_microkernel_mask {
    ($self:expr, $simd:expr, $mr:expr, $a:expr, $b:expr, $c:expr, $k:expr, $beta:expr, $mask:expr) => {
        match $mr {
            1 => $self.microkernel_mask::<1, _>($simd, $a, $b, $c, $k, $beta, $mask),
            2 => $self.microkernel_mask::<2, _>($simd, $a, $b, $c, $k, $beta, $mask),
            3 => $self.microkernel_mask::<3, _>($simd, $a, $b, $c, $k, $beta, $mask),
            4 => $self.microkernel_mask::<4, _>($simd, $a, $b, $c, $k, $beta, $mask),
            5 => $self.microkernel_mask::<5, _>($simd, $a, $b, $c, $k, $beta, $mask),
            6 => $self.microkernel_mask::<6, _>($simd, $a, $b, $c, $k, $beta, $mask),
            7 => $self.microkernel_mask::<7, _>($simd, $a, $b, $c, $k, $beta, $mask),
            8 => $self.microkernel_mask::<8, _>($simd, $a, $b, $c, $k, $beta, $mask),
            9 => $self.microkernel_mask::<9, _>($simd, $a, $b, $c, $k, $beta, $mask),
            10 => $self.microkernel_mask::<10, _>($simd, $a, $b, $c, $k, $beta, $mask),
            11 => $self.microkernel_mask::<11, _>($simd, $a, $b, $c, $k, $beta, $mask),
            12 => $self.microkernel_mask::<12, _>($simd, $a, $b, $c, $k, $beta, $mask),
            13 => $self.microkernel_mask::<13, _>($simd, $a, $b, $c, $k, $beta, $mask),
            14 => $self.microkernel_mask::<14, _>($simd, $a, $b, $c, $k, $beta, $mask),
            15 => $self.microkernel_mask::<15, _>($simd, $a, $b, $c, $k, $beta, $mask),
            _ => $self.microkernel_mask::<16, _>($simd, $a, $b, $c, $k, $beta, $mask),
        }
    };
}

macro_rules! define_nano_matmul {
    ($ty:ident) => {
        paste! {
            struct [<NanoMatmul $ty:upper>]<const MR: usize, const NRV: usize> {
                a: *const $ty,
                b: *const $ty,
                c: *mut $ty,
                m: usize,
                n: usize,
                k: usize,
                lda: usize,
                ldb: usize,
                ldc: usize,
                mc: usize,
                nc: usize,
                kc: usize,
                alpha: $ty,
                beta: $ty,
            }

            impl <const MR: usize, const NRV: usize> [<NanoMatmul $ty:upper>] <MR, NRV> {
                #[inline(always)]
                unsafe fn microkernel_full<const M: usize, const N: usize, S: Simd>(&self, simd: S, a: *const $ty, b: *const $ty, c: *mut $ty, k: usize, beta: $ty) {
                    let mut acc = [[simd.[<splat_ $ty>](0.0); N]; M];
                    let mut b_acc = [simd.[<splat_ $ty>](0.0); N];

                    for p in 0..k {
                        let bp = b.add(p * self.ldb);
                        for r in 0..N {
                            b_acc[r] = simd.[<load_unchecked_raw_ptr_ $ty>](bp.add(r * S::[<$ty _lanes>]));
                        }

                        for i in 0..M {
                            let av = simd.[<splat_ $ty>](*a.add(i * self.lda + p));
                            for r in 0..N {
                                acc[i][r] = simd.[<mul_add_ $ty>](av, b_acc[r], acc[i][r]);
                            }
                        }
                    }

                    if beta == 0.0 {
                        if self.alpha == 1.0 {
                            for i in 0..M {
                                let cp = c.add(i * self.ldc);
                                for r in 0..N {
                                    let value = acc[i][r];
                                    simd.[<store_unchecked_raw_ptr_ $ty>](cp.add(r * S::[<$ty _lanes>]), value);
                                }
                            }
                        } else {
                            let alpha = simd.[<splat_ $ty>](self.alpha);

                            for i in 0..M {
                                let cp = c.add(i * self.ldc);
                                for r in 0..N {
                                    let value = simd.[<mul_ $ty>](alpha, acc[i][r]);
                                    simd.[<store_unchecked_raw_ptr_ $ty>](cp.add(r * S::[<$ty _lanes>]), value);
                                }
                            }
                        }
                    } else if beta == 1.0 {
                        if self.alpha == 1.0 {
                            for i in 0..M {
                                let cp = c.add(i * self.ldc);
                                for r in 0..N {
                                    let cv = cp.add(r * S::[<$ty _lanes>]);
                                    let value = simd.[<add_ $ty>](simd.[<load_unchecked_raw_ptr_ $ty>](cv), acc[i][r]);
                                    simd.[<store_unchecked_raw_ptr_ $ty>](cv, value);
                                }
                            }
                        } else {
                            let alpha = simd.[<splat_ $ty>](self.alpha);

                            for i in 0..M {
                                let cp = c.add(i * self.ldc);
                                for r in 0..N {
                                    let cv = cp.add(r * S::[<$ty _lanes>]);
                                    let value = simd.[<mul_add_ $ty>](alpha, acc[i][r], simd.[<load_unchecked_raw_ptr_ $ty>](cv));
                                    simd.[<store_unchecked_raw_ptr_ $ty>](cv, value);
                                }
                            }
                        }
                    } else {
                        let beta = simd.[<splat_ $ty>](beta);
                        if self.alpha == 1.0 {
                            for i in 0..M {
                                let cp = c.add(i * self.ldc);
                                for r in 0..N {
                                    let cv = cp.add(r * S::[<$ty _lanes>]);
                                    let value = simd.[<mul_add_ $ty>](beta, simd.[<load_unchecked_raw_ptr_ $ty>](cv), acc[i][r]);
                                    simd.[<store_unchecked_raw_ptr_ $ty>](cv, value);
                                }
                            }
                        } else {
                            let alpha = simd.[<splat_ $ty>](self.alpha);

                            for i in 0..M {
                                let cp = c.add(i * self.ldc);
                                for r in 0..N {
                                    let cv = cp.add(r * S::[<$ty _lanes>]);
                                    let value = simd.[<mul_add_ $ty>](beta, simd.[<load_unchecked_raw_ptr_ $ty>](cv), simd.[<mul_ $ty>](alpha, acc[i][r]));
                                    simd.[<store_unchecked_raw_ptr_ $ty>](cv, value);
                                }
                            }
                        }
                    }
                }

                #[inline(always)]
                unsafe fn microkernel_mask<const M: usize, S: Simd>(&self, simd: S, a: *const $ty, b: *const $ty, c: *mut $ty, k: usize, beta: $ty, mask: S::[<m $ty>]) {
                    let mut acc = [simd.[<splat_ $ty>](0.0); M];

                    for p in 0..k {
                        let bv = simd.[<load_masked_unchecked_raw_ptr_ $ty>](b.add(p * self.ldb), mask);
                        for i in 0..M {
                            let av = simd.[<splat_ $ty>](*a.add(i * self.lda + p));
                            acc[i] = simd.[<mul_add_ $ty>](av, bv, acc[i]);
                        }
                    }

                    if beta == 0.0 {
                        if self.alpha == 1.0 {
                            for i in 0..M {
                                let value = acc[i];
                                simd.[<store_masked_unchecked_raw_ptr_ $ty>](c.add(i * self.ldc), value, mask);
                            }
                        } else {
                            let alpha = simd.[<splat_ $ty>](self.alpha);

                            for i in 0..M {
                                let value = simd.[<mul_ $ty>](alpha, acc[i]);
                                simd.[<store_masked_unchecked_raw_ptr_ $ty>](c.add(i * self.ldc), value, mask);
                            }
                        }
                    } else if beta == 1.0 {
                        if self.alpha == 1.0 {
                            for i in 0..M {
                                let cv = c.add(i * self.ldc);
                                let value = simd.[<add_ $ty>](simd.[<load_masked_unchecked_raw_ptr_ $ty>](cv, mask), acc[i]);
                                simd.[<store_masked_unchecked_raw_ptr_ $ty>](cv, value, mask);
                            }
                        } else {
                            let alpha = simd.[<splat_ $ty>](self.alpha);

                            for i in 0..M {
                                let cv = c.add(i * self.ldc);
                                let value = simd.[<mul_add_ $ty>](alpha, acc[i], simd.[<load_masked_unchecked_raw_ptr_ $ty>](cv, mask));
                                simd.[<store_masked_unchecked_raw_ptr_ $ty>](cv, value, mask);
                            }
                        }
                    } else {
                        let beta = simd.[<splat_ $ty>](beta);

                        if self.alpha == 1.0 {
                            for i in 0..M {
                                let cv = c.add(i * self.ldc);
                                let value = simd.[<mul_add_ $ty>](beta, simd.[<load_masked_unchecked_raw_ptr_ $ty>](cv, mask), acc[i]);
                                simd.[<store_masked_unchecked_raw_ptr_ $ty>](cv, value, mask);
                            }
                        } else {
                            let alpha = simd.[<splat_ $ty>](self.alpha);

                            for i in 0..M {
                                let cv = c.add(i * self.ldc);
                                let value = simd.[<mul_add_ $ty>](alpha, acc[i], simd.[<mul_ $ty>](beta, simd.[<load_masked_unchecked_raw_ptr_ $ty>](cv, mask)));
                                simd.[<store_masked_unchecked_raw_ptr_ $ty>](cv, value, mask);
                            }
                        }
                    }
                }
            }

            impl <const MR: usize, const NRV: usize> SimdOp for [<NanoMatmul $ty:upper>] <MR, NRV> {
                type Result = ();

                #[inline(always)]
                fn call<S: katar::traits::Simd>(self, simd: S) -> Self::Result {
                    let nr = NRV * S::[<$ty _lanes>];

                    for jc in (0..self.n).step_by(self.nc) {
                        let nc = self.nc.min(self.n - jc);

                        for pc in (0..self.k).step_by(self.kc) {
                            let kc = self.kc.min(self.k - pc);
                            let beta = if pc == 0 { self.beta } else { 1.0 };

                            for ic in (0..self.m).step_by(self.mc) {
                                let mc = self.mc.min(self.m - ic);

                                for i in (0..mc).step_by(MR) {
                                    let mr = MR.min(mc - i);
                                    let ap = unsafe { self.a.add((ic + i) * self.lda + pc) };
                                    let bp = unsafe { self.b.add(pc * self.ldb + jc) };
                                    let cp = unsafe { self.c.add((ic + i) * self.ldc + jc) };

                                    let mut j = 0;
                                    while j + nr <= nc {
                                        unsafe { dispatch_microkernel_full!(&self, simd, mr, NRV, ap, bp.add(j), cp.add(j), kc, beta) };
                                        j += nr;
                                    }
                                    while j + S::[<$ty _lanes>] <= nc {
                                        unsafe { dispatch_microkernel_full!(&self, simd, mr, 1, ap, bp.add(j), cp.add(j), kc, beta) };
                                        j += S::[<$ty _lanes>];
                                    }
                                    if j < nc {
                                        let rem = nc - j;
                                        let bits = if rem >= 64 { u64::MAX } else { (1u64 << rem) - 1 };
                                        let mask = S::[<m $ty>]::from_bits(bits);

                                        unsafe { dispatch_microkernel_mask!(&self, simd, mr, ap, bp.add(j), cp.add(j), kc, beta, mask) };
                                    }
                                }
                            }
                        }
                    }
                }
            }

            #[inline]
            pub(crate) unsafe fn [<nano_compute_matmul_ $ty>]<const MR: usize, const NRV: usize>(ctx: SimdContext, a: *const $ty, b: *const $ty, c: *mut $ty, m: usize, n: usize, k: usize, lda: usize, ldb: usize, ldc: usize, mc: usize, nc: usize, kc: usize, alpha: $ty, beta: $ty) {
                ctx.dispatch([<NanoMatmul $ty:upper>]::<MR, NRV>{ a, b, c, m, n, k, lda, ldb, ldc, mc, nc, kc, alpha, beta })
            }

            /// Low-level matrix multiplication driver: `C = alpha * A * B + beta * C`.
            ///
            /// `MR` is the microkernel row count (`1..=16`), `NRV` is the number of vector
            /// accumulators, and `mc`, `nc`, `kc` control cache blocking.
            ///
            /// # Safety
            ///
            /// `c` must be valid for writes to `m` rows with stride `ldc` (at least `n` columns).
            /// If `alpha != 0` and `k > 0`, `a` and `b` must be valid for reads with the given
            /// dimensions and strides. `NRV`, `mc`, `nc`, and `kc` must be non-zero.
            #[inline]
            pub unsafe fn [<nano_driver_matmul_ $ty>]<const MR: usize, const NRV: usize>(ctx: SimdContext, a: *const $ty, b: *const $ty, c: *mut $ty, m: usize, n: usize, k: usize, lda: usize, ldb: usize, ldc: usize, mc: usize, nc: usize, kc: usize, alpha: $ty, beta: $ty) {
                if m == 0 || n == 0 {
                    return;
                }

                assert!(!c.is_null());
                assert!(ldc >= n);

                if alpha == 0.0 || k == 0 {
                    crate::dependencies::[<scale_c_ $ty>](ctx, c, m, n, ldc, beta);
                    return;
                }

                assert!(NRV > 0);
                assert!(MR > 0 && MR <= 16);

                assert!(!a.is_null());
                assert!(!b.is_null());

                assert!(lda >= k);
                assert!(ldb >= n);

                assert!(mc > 0);
                assert!(nc > 0);
                assert!(kc > 0);

                [<nano_compute_matmul_ $ty>]::<MR, NRV>(ctx, a, b, c, m, n, k, lda, ldb, ldc, mc, nc, kc, alpha, beta);
            }

            /// Multiplies row-major matrices: `C = alpha * A * B + beta * C`.
            ///
            /// `MR` is the microkernel row count (`1..=16`), `NRV` is the number of vector
            /// accumulators, and `mc`, `nc`, `kc` control cache blocking. Leading dimensions
            /// are `lda`, `ldb`, and `ldc`.
            ///
            /// # Panics
            ///
            /// Panics if the dimensions, strides, tile parameters, or slice lengths are invalid.
            #[inline]
            pub fn [<nano_matmul_ $ty>]<const MR: usize, const NRV: usize>(ctx: SimdContext, a: &[$ty], b: &[$ty], c: &mut [$ty], m: usize, n: usize, k: usize, lda: usize, ldb: usize, ldc: usize, mc: usize, nc: usize, kc: usize, alpha: $ty, beta: $ty) {
                if m == 0 || n == 0 {
                    return;
                }

                assert!(ldc >= n);
                assert!(c.len() >= (m - 1) * ldc + n);

                if alpha == 0.0 || k == 0 {
                    unsafe { crate::dependencies::[<scale_c_ $ty>](ctx, c.as_mut_ptr(), m, n, ldc, beta); }
                    return;
                }

                assert!(NRV > 0);
                assert!(MR > 0 && MR <= 16);

                assert!(lda >= k);
                assert!(ldb >= n);

                assert!(a.len() >= (m - 1) * lda + k);
                assert!(b.len() >= (k - 1) * ldb + n);

                assert!(mc > 0);
                assert!(nc > 0);
                assert!(kc > 0);

                unsafe { [<nano_compute_matmul_ $ty>]::<MR, NRV>(ctx, a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), m, n, k, lda, ldb, ldc, mc, nc, kc, alpha, beta); }
            }
        }
    };
}

define_nano_matmul!(f32);
define_nano_matmul!(f64);

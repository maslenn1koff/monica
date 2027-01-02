extern crate std;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::vec::Vec;

use crate::SimdContext;

fn contexts() -> Vec<(&'static str, SimdContext)> {
    let v = std::vec![
        ("fallback", SimdContext::with_fallback()),
        ("auto", SimdContext::new())
    ];

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let v = {
        let mut v = v;
        if let Some(c) = SimdContext::with_sse2() {
            v.push(("sse2", c));
        }
        if let Some(c) = SimdContext::with_sse41() {
            v.push(("sse41", c));
        }
        if let Some(c) = SimdContext::with_avx2_fma() {
            v.push(("avx2_fma", c));
        }
        #[cfg(feature = "avx512")]
        if let Some(c) = SimdContext::with_avx512() {
            v.push(("avx512", c));
        }
        v
    };

    v
}

fn panics<F: FnOnce()>(f: F) -> bool {
    catch_unwind(AssertUnwindSafe(f)).is_err()
}

macro_rules! define_nano_matmul_tests {
    ($module:ident, $ty:ident, $matmul:ident, $driver:ident, $tol:expr) => {
        mod $module {
            use super::*;
            use crate::nano::$driver;
            use crate::nano::$matmul;

            fn run_case<const MR: usize, const NRV: usize>(ctx_name: &str, ctx: SimdContext, m: usize, n: usize, k: usize, lda: usize, ldb: usize, ldc: usize, mc: usize, nc: usize, kc: usize, alpha: $ty, beta: $ty) {
                assert!(m > 0 && n > 0 && k > 0);
                assert!(lda >= k && ldb >= n && ldc >= n);
                assert!(mc > 0 && nc > 0 && kc > 0);

                let a_len = (m - 1) * lda + k;
                let b_len = (k - 1) * ldb + n;
                let c_len = (m - 1) * ldc + n;
                let c_full_len = (m + 1) * ldc + 3;

                let a: Vec<$ty> = (0..a_len).map(|idx| (((idx * 7 + 3) % 23) as i64 - 11) as $ty * (0.125 as $ty)).collect();
                let b: Vec<$ty> = (0..b_len).map(|idx| (((idx * 11 + 5) % 29) as i64 - 14) as $ty * (0.0625 as $ty)).collect();
                let c_initial: Vec<$ty> = (0..c_full_len).map(|idx| (((idx * 5 + 1) % 17) as i64 - 8) as $ty * (0.25 as $ty)).collect();
                let mut c = c_initial.clone();

                let mut expected = c_initial.clone();
                for i in 0..m {
                    for j in 0..n {
                        let mut sum = 0.0f64;
                        for p in 0..k {
                            sum += a[i * lda + p] as f64 * b[p * ldb + j] as f64;
                        }
                        let old = c_initial[i * ldc + j] as f64;
                        expected[i * ldc + j] = (alpha as f64 * sum + beta as f64 * old) as $ty;
                    }
                }

                $matmul::<MR, NRV>(ctx, &a, &b, &mut c, m, n, k, lda, ldb, ldc, mc, nc, kc, alpha, beta);

                for i in 0..m {
                    for j in 0..n {
                        let got = c[i * ldc + j];
                        let exp = expected[i * ldc + j];
                        let tol = ($tol as f64) * (1.0 + (exp as f64).abs());
                        assert!(((got - exp) as f64).abs() <= tol, "ctx={ctx_name} MR={MR} NRV={NRV} m={m} n={n} k={k} lda={lda} ldb={ldb} ldc={ldc} mc={mc} nc={nc} kc={kc} alpha={alpha} beta={beta} at ({i},{j}): got={got} exp={exp}");
                    }
                }
                for (idx, (&got, &old)) in c.iter().zip(c_initial.iter()).enumerate() {
                    let row = idx / ldc;
                    let col = idx % ldc;
                    let active = row < m && col < n;
                    assert!(active || got.to_bits() == old.to_bits(), "ctx={ctx_name} padding modified at idx={idx}");
                }

                let mut c_min = c_initial[..c_len].to_vec();
                $matmul::<MR, NRV>(ctx, &a, &b, &mut c_min, m, n, k, lda, ldb, ldc, mc, nc, kc, alpha, beta);
                for i in 0..m {
                    for j in 0..n {
                        let got = c_min[i * ldc + j];
                        let exp = expected[i * ldc + j];
                        let tol = ($tol as f64) * (1.0 + (exp as f64).abs());
                        assert!(((got - exp) as f64).abs() <= tol, "minimal C mismatch ctx={ctx_name} MR={MR} NRV={NRV} at ({i},{j}): got={got} exp={exp}");
                    }
                }
            }

            #[test]
            fn gemm_matches_reference() {
                let cases = [
                    (1usize, 1usize, 1usize, 1usize, 1usize, 1usize, 1usize, 1usize, 1usize, 1.0 as $ty, 0.0 as $ty),
                    (1, 9, 3, 4, 11, 12, 2, 4, 2, 2.0, 1.0),
                    (3, 1, 5, 6, 2, 3, 2, 1, 3, -1.5, 0.5),
                    (5, 7, 4, 7, 9, 11, 3, 5, 2, 1.0, -2.0),
                    (6, 17, 9, 10, 19, 23, 4, 16, 4, 1.5, 0.25),
                    (9, 16, 13, 15, 20, 21, 5, 8, 5, -0.75, 1.0),
                    (17, 33, 7, 9, 36, 40, 3, 17, 3, 2.5, 3.0),
                ];

                for (name, ctx) in contexts() {
                    for &(m, n, k, lda, ldb, ldc, mc, nc, kc, alpha, beta) in &cases {
                        run_case::<6, 2>(name, ctx, m, n, k, lda, ldb, ldc, mc, nc, kc, alpha, beta);
                    }
                }
            }

            #[test]
            fn gemm_alpha_beta_branches() {
                let alpha_beta = [
                    (0.0 as $ty, 0.0 as $ty),
                    (0.0, 1.0),
                    (0.0, -1.5),
                    (1.0, 0.0),
                    (1.0, 1.0),
                    (1.0, -1.5),
                    (2.5, 0.0),
                    (2.5, 1.0),
                    (2.5, -1.5),
                ];

                for (name, ctx) in contexts() {
                    for (idx, &(alpha, beta)) in alpha_beta.iter().enumerate() {
                        let n = [3usize, 17, 33][idx % 3];
                        run_case::<6, 2>(name, ctx, 5 + (idx % 2), n, 3 + (idx % 4), 7, n + 2, n + 4, 3, 16, 3, alpha, beta);
                    }
                }
            }

            macro_rules! mr_case {
                ($mr:literal, $name:expr, $ctx:expr) => {
                    run_case::<$mr, 2>($name, $ctx, $mr + 2, 17, 5, 6, 19, 21, 4, 16, 3, 1.5 as $ty, -0.5 as $ty);
                };
            }

            #[test]
            fn mr_nrv_dispatch() {
                for (name, ctx) in contexts() {
                    for m in 1..=16 {
                        run_case::<16, 2>(name, ctx, m, 17, 3, 4, 19, 21, 8, 16, 2, 1.0 as $ty, 0.0 as $ty);
                    }

                    mr_case!(1, name, ctx);
                    mr_case!(2, name, ctx);
                    mr_case!(3, name, ctx);
                    mr_case!(4, name, ctx);
                    mr_case!(5, name, ctx);
                    mr_case!(6, name, ctx);
                    mr_case!(7, name, ctx);
                    mr_case!(8, name, ctx);
                    mr_case!(9, name, ctx);
                    mr_case!(10, name, ctx);
                    mr_case!(11, name, ctx);
                    mr_case!(12, name, ctx);
                    mr_case!(13, name, ctx);
                    mr_case!(14, name, ctx);
                    mr_case!(15, name, ctx);
                    mr_case!(16, name, ctx);

                    run_case::<4, 1>(name, ctx, 6, 33, 7, 8, 35, 38, 3, 17, 3, 1.5 as $ty, -0.5 as $ty);
                    run_case::<4, 3>(name, ctx, 5, 48, 9, 10, 50, 53, 4, 16, 4, 1.0 as $ty, 2.0 as $ty);
                    run_case::<3, 4>(name, ctx, 5, 33, 7, 8, 35, 38, 3, 16, 2, -1.0 as $ty, 0.5 as $ty);
                }
            }

            #[test]
            fn scale_edge_cases_and_zero_dims() {
                for (name, ctx) in contexts() {
                    for &beta in &[0.0 as $ty, 1.0, -2.5, 3.0] {
                        for &(m, n, ldc) in &[(1usize, 1usize, 1usize), (3, 5, 5), (4, 17, 20), (2, 64, 70)] {
                            for &via_alpha_zero in &[true, false] {
                                let c_init: Vec<$ty> = (0..(m + 1) * ldc + 3).map(|i| ((i * 13 + 7) % 31) as $ty - (15.0 as $ty)).collect();
                                let mut c = c_init.clone();

                                let (alpha, k) = if via_alpha_zero { (0.0 as $ty, 4) } else { (2.0 as $ty, 0) };
                                $matmul::<4, 2>(ctx, &[], &[], &mut c, m, n, k, 0, 0, ldc, 4, 8, 4, alpha, beta);

                                for i in 0..m {
                                    for j in 0..n {
                                        let idx = i * ldc + j;
                                        let exp = if beta == 0.0 { 0.0 as $ty } else if beta == 1.0 { c_init[idx] } else { c_init[idx] * beta };
                                        let got = c[idx];
                                        let tol = ($tol as f64) * (1.0 + (exp as f64).abs());
                                        assert!(((got - exp) as f64).abs() <= tol, "scale mismatch ctx={name} beta={beta} m={m} n={n} ldc={ldc} at ({i},{j}): got={got} exp={exp}");
                                    }
                                }
                                for (idx, (&got, &old)) in c.iter().zip(c_init.iter()).enumerate() {
                                    let row = idx / ldc;
                                    let col = idx % ldc;
                                    let active = row < m && col < n;
                                    assert!(active || got.to_bits() == old.to_bits(), "scale padding modified ctx={name} idx={idx}");
                                }
                            }
                        }
                    }

                    let mut c = [1.0 as $ty, 2.0, 3.0, 4.0];
                    let before = c;
                    $matmul::<4, 2>(ctx, &[], &[], &mut c, 0, 3, 2, 0, 3, 3, 4, 4, 4, 2.0, 0.0);
                    $matmul::<4, 2>(ctx, &[], &[], &mut c, 3, 0, 2, 2, 0, 0, 4, 4, 4, 2.0, 0.0);
                    assert_eq!(c, before);
                }
            }

            #[test]
            fn validation_rejects_invalid_arguments() {
                let ctx = SimdContext::new();
                let one = 1.0 as $ty;
                let zero = 0.0 as $ty;

                assert!(panics(|| { let a = [one; 4]; let b = [one; 4]; let mut c = [zero; 3]; $matmul::<4, 2>(ctx, &a, &b, &mut c, 2, 2, 2, 2, 2, 2, 2, 2, 2, one, zero); }));
                assert!(panics(|| { let a = [one; 4]; let b = [one; 4]; let mut c = [zero; 4]; $matmul::<4, 2>(ctx, &a, &b, &mut c, 2, 2, 2, 2, 2, 1, 2, 2, 2, one, zero); }));
                assert!(panics(|| { let a = [one; 4]; let b = [one; 4]; let mut c = [zero; 4]; $matmul::<4, 2>(ctx, &a, &b, &mut c, 2, 2, 3, 2, 2, 2, 2, 2, 2, one, zero); }));
                assert!(panics(|| { let a = [one; 4]; let b = [one; 4]; let mut c = [zero; 4]; $matmul::<4, 2>(ctx, &a, &b, &mut c, 2, 2, 2, 2, 1, 2, 2, 2, 2, one, zero); }));
                assert!(panics(|| { let a = [one; 3]; let b = [one; 4]; let mut c = [zero; 4]; $matmul::<4, 2>(ctx, &a, &b, &mut c, 2, 2, 2, 2, 2, 2, 2, 2, 2, one, zero); }));
                assert!(panics(|| { let a = [one; 4]; let b = [one; 3]; let mut c = [zero; 4]; $matmul::<4, 2>(ctx, &a, &b, &mut c, 2, 2, 2, 2, 2, 2, 2, 2, 2, one, zero); }));
                assert!(panics(|| { let a = [one; 4]; let b = [one; 4]; let mut c = [zero; 4]; $matmul::<0, 2>(ctx, &a, &b, &mut c, 2, 2, 2, 2, 2, 2, 2, 2, 2, one, zero); }));
                assert!(panics(|| { let a = [one; 4]; let b = [one; 4]; let mut c = [zero; 4]; $matmul::<17, 2>(ctx, &a, &b, &mut c, 2, 2, 2, 2, 2, 2, 2, 2, 2, one, zero); }));
                assert!(panics(|| { let a = [one; 4]; let b = [one; 4]; let mut c = [zero; 4]; $matmul::<4, 0>(ctx, &a, &b, &mut c, 2, 2, 2, 2, 2, 2, 2, 2, 2, one, zero); }));
                assert!(panics(|| { let a = [one; 4]; let b = [one; 4]; let mut c = [zero; 4]; $matmul::<4, 2>(ctx, &a, &b, &mut c, 2, 2, 2, 2, 2, 2, 0, 2, 2, one, zero); }));
                assert!(panics(|| { let a = [one; 4]; let b = [one; 4]; let mut c = [zero; 4]; $matmul::<4, 2>(ctx, &a, &b, &mut c, 2, 2, 2, 2, 2, 2, 2, 0, 2, one, zero); }));
                assert!(panics(|| { let a = [one; 4]; let b = [one; 4]; let mut c = [zero; 4]; $matmul::<4, 2>(ctx, &a, &b, &mut c, 2, 2, 2, 2, 2, 2, 2, 2, 0, one, zero); }));
            }

            #[test]
            fn driver_matches_reference() {
                let m = 5usize;
                let n = 9usize;
                let k = 4usize;
                let lda = k + 2;
                let ldb = n + 1;
                let ldc = n + 3;
                let a: Vec<$ty> = (0..(m - 1) * lda + k).map(|idx| (((idx * 3 + 1) % 19) as i64 - 9) as $ty * (0.25 as $ty)).collect();
                let b: Vec<$ty> = (0..(k - 1) * ldb + n).map(|idx| (((idx * 5 + 2) % 23) as i64 - 11) as $ty * (0.125 as $ty)).collect();
                let c_init: Vec<$ty> = (0..(m + 1) * ldc + 2).map(|idx| (((idx * 7 + 4) % 13) as i64 - 6) as $ty * (0.5 as $ty)).collect();

                for (name, ctx) in contexts() {
                    let alpha = 1.5 as $ty;
                    let beta = -2.0 as $ty;
                    let mut c = c_init.clone();
                    let mut expected = c_init.clone();
                    for i in 0..m {
                        for j in 0..n {
                            let mut sum = 0.0f64;
                            for p in 0..k {
                                sum += a[i * lda + p] as f64 * b[p * ldb + j] as f64;
                            }
                            let old = c_init[i * ldc + j] as f64;
                            expected[i * ldc + j] = (alpha as f64 * sum + beta as f64 * old) as $ty;
                        }
                    }

                    unsafe { $driver::<4, 2>(ctx, a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), m, n, k, lda, ldb, ldc, 3, 5, 2, alpha, beta); }

                    for i in 0..m {
                        for j in 0..n {
                            let got = c[i * ldc + j];
                            let exp = expected[i * ldc + j];
                            let tol = ($tol as f64) * (1.0 + (exp as f64).abs());
                            assert!(((got - exp) as f64).abs() <= tol, "driver mismatch ctx={name} at ({i},{j}): got={got} exp={exp}");
                        }
                    }
                    for (idx, (&got, &old)) in c.iter().zip(c_init.iter()).enumerate() {
                        let row = idx / ldc;
                        let col = idx % ldc;
                        let active = row < m && col < n;
                        assert!(active || got.to_bits() == old.to_bits(), "driver padding modified ctx={name} idx={idx}");
                    }

                    let mut c_scale = c_init.clone();
                    unsafe { $driver::<4, 2>(ctx, core::ptr::null(), core::ptr::null(), c_scale.as_mut_ptr(), m, n, k, lda, ldb, ldc, 3, 5, 2, 0.0 as $ty, 2.0 as $ty); }
                    for i in 0..m {
                        for j in 0..n {
                            let idx = i * ldc + j;
                            let got = c_scale[idx];
                            let exp = c_init[idx] * (2.0 as $ty);
                            let tol = ($tol as f64) * (1.0 + (exp as f64).abs());
                            assert!(((got - exp) as f64).abs() <= tol, "driver scale mismatch ctx={name} at ({i},{j}): got={got} exp={exp}");
                        }
                    }
                }
            }
        }
    };
}

define_nano_matmul_tests!(
    f32_tests,
    f32,
    nano_matmul_f32,
    nano_driver_matmul_f32,
    5.0e-4
);
define_nano_matmul_tests!(
    f64_tests,
    f64,
    nano_matmul_f64,
    nano_driver_matmul_f64,
    1.0e-10
);

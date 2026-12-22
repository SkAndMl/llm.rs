use std::arch::aarch64::*;

use crate::nn::ops::dot;


fn kernel<const MR: usize, const NR: usize>(
    x: [&[f32]; MR],
    w: [&[f32]; NR],
) -> [[f32; NR]; MR] {
    let k = x[0].len();

    assert!(x.iter().all(|row| row.len() == k));
    assert!(w.iter().all(|row| row.len() == k));
    assert!(k%4 == 0);

    unsafe {
        let mut acc = [
            [
                vdupq_n_f32(0.0); NR
            ]; MR
        ];

        for p in (0..k).step_by(4) {
            let a: [_; MR] = std::array::from_fn(|i| {
                vld1q_f32(x[i].as_ptr().add(p))
            });

            let b: [_; NR] = std::array::from_fn(|i| {
                vld1q_f32(w[i].as_ptr().add(p))
            });

            for i in 0..MR {
                for j in 0..NR {
                    acc[i][j] = vfmaq_f32(acc[i][j], a[i], b[j]);
                }
            }
        }

        std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                vaddvq_f32(acc[i][j])
            }) 
        })
    }
}


pub fn matmul(x: &[f32], w: &[f32], y: &mut [f32], M: usize, N: usize, K: usize) {
    assert_eq!(x.len(), M * K);
    assert_eq!(w.len(), N * K);
    assert_eq!(y.len(), M * N);

    const KERNEL_SIZE: usize = 4;

    for m in (0..M).step_by(KERNEL_SIZE) {
        for n in (0..N).step_by(KERNEL_SIZE) {
            if m + KERNEL_SIZE <= M && n + KERNEL_SIZE <= N {
                let input = std::array::from_fn(|i| {
                    &x[(m+i)*K..(m+i+1)*K]
                });
                let weight = std::array::from_fn(|i| {
                    &w[(n+i)*K..(n+i+1)*K]
                });

                let tile = kernel::<KERNEL_SIZE, KERNEL_SIZE>(input, weight);

                for i in 0..KERNEL_SIZE {
                    for j in 0..KERNEL_SIZE {
                        y[(m+i)*N+n+j] = tile[i][j];
                    }
                }
            } else {
                for r in m..(m + KERNEL_SIZE).min(M) {
                    for c in n..(n + KERNEL_SIZE).min(N) {
                        let x_row = &x[r*K..(r+1)*K];
                        let w_row = &w[c*K..(c+1)*K];
                        
                        y[r * N + c] = dot(x_row, w_row);
                    }
                }
            }
        }
    }
}

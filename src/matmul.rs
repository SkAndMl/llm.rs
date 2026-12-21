use std::arch::aarch64::*;

use crate::nn::ops::dot;

fn kernel_2x2(x0: &[f32], x1: &[f32], w0: &[f32], w1: &[f32]) -> [f32; 4] {
    let k = x0.len();

    assert_eq!(x1.len(), k);
    assert_eq!(w0.len(), k);
    assert_eq!(w1.len(), k);

    let end = k / 4 * 4;

    let mut c = unsafe {
        let mut c00 = vdupq_n_f32(0.0);
        let mut c01 = vdupq_n_f32(0.0);
        let mut c10 = vdupq_n_f32(0.0);
        let mut c11 = vdupq_n_f32(0.0);

        for i in (0..end).step_by(4) {
            let a0 = vld1q_f32(x0.as_ptr().add(i));
            let a1 = vld1q_f32(x1.as_ptr().add(i));
            let b0 = vld1q_f32(w0.as_ptr().add(i));
            let b1 = vld1q_f32(w1.as_ptr().add(i));

            c00 = vfmaq_f32(c00, a0, b0);
            c01 = vfmaq_f32(c01, a0, b1);
            c10 = vfmaq_f32(c10, a1, b0);
            c11 = vfmaq_f32(c11, a1, b1);
        }

        [
            vaddvq_f32(c00),
            vaddvq_f32(c01),
            vaddvq_f32(c10),
            vaddvq_f32(c11),
        ]
    };

    for i in end..k {
        c[0] += x0[i] * w0[i];
        c[1] += x0[i] * w1[i];
        c[2] += x1[i] * w0[i];
        c[3] += x1[i] * w1[i];
    }

    c
}

pub fn matmul(x: &[f32], w: &[f32], y: &mut [f32], m: usize, n: usize, k: usize) {
    assert_eq!(x.len(), m * k);
    assert_eq!(w.len(), n * k);
    assert_eq!(y.len(), m * n);

    for i in (0..m).step_by(2) {
        for j in (0..n).step_by(2) {
            if i + 1 < m && j + 1 < n {
                let x0 = &x[i * k..(i + 1) * k];
                let x1 = &x[(i + 1) * k..(i + 2) * k];

                let w0 = &w[j * k..(j + 1) * k];
                let w1 = &w[(j + 1) * k..(j + 2) * k];

                let c = kernel_2x2(x0, x1, w0, w1);

                y[i * n + j] = c[0];
                y[i * n + j + 1] = c[1];
                y[(i + 1) * n + j] = c[2];
                y[(i + 1) * n + j + 1] = c[3];
            } else {
                for r in i..(i + 2).min(m) {
                    for c in j..(j + 2).min(n) {
                        let x_row = &x[r*k..(r+1)*k];
                        let w_row = &w[c*k..(c+1)*k];
                        
                        y[r * n + c] = dot(x_row, w_row);
                    }
                }
            }
        }
    }
}

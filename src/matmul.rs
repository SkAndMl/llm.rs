use crate::nn::ops::dot;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
fn kernel<const MR: usize, const NR: usize>(x: [&[f32]; MR], w: [&[f32]; NR]) -> [[f32; NR]; MR] {
    use std::arch::aarch64::*;

    let k = x[0].len();

    assert!(x.iter().all(|row| row.len() == k));
    assert!(w.iter().all(|row| row.len() == k));
    assert!(k.is_multiple_of(4));

    // SAFETY: NEON is enabled and every load reads four elements within a checked row.
    unsafe {
        let mut acc = [[vdupq_n_f32(0.0); NR]; MR];

        for p in (0..k).step_by(4) {
            let a: [_; MR] = std::array::from_fn(|i| vld1q_f32(x[i].as_ptr().add(p)));

            let b: [_; NR] = std::array::from_fn(|i| vld1q_f32(w[i].as_ptr().add(p)));

            for i in 0..MR {
                for j in 0..NR {
                    acc[i][j] = vfmaq_f32(acc[i][j], a[i], b[j]);
                }
            }
        }

        std::array::from_fn(|i| std::array::from_fn(|j| vaddvq_f32(acc[i][j])))
    }
}

pub fn matmul(x: &[f32], w: &[f32], y: &mut [f32], rows: usize, cols: usize, depth: usize) {
    assert_eq!(x.len(), rows * depth);
    assert_eq!(w.len(), cols * depth);
    assert_eq!(y.len(), rows * cols);

    const KERNEL_SIZE: usize = 4;

    for n in (0..cols).step_by(KERNEL_SIZE) {
        for m in (0..rows).step_by(KERNEL_SIZE) {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            if m + KERNEL_SIZE <= rows && n + KERNEL_SIZE <= cols && depth.is_multiple_of(4) {
                let input = std::array::from_fn(|i| &x[(m + i) * depth..(m + i + 1) * depth]);
                let weight = std::array::from_fn(|i| &w[(n + i) * depth..(n + i + 1) * depth]);

                let tile = kernel::<KERNEL_SIZE, KERNEL_SIZE>(input, weight);

                for i in 0..KERNEL_SIZE {
                    for j in 0..KERNEL_SIZE {
                        y[(m + i) * cols + n + j] = tile[i][j];
                    }
                }
                continue;
            }

            // Portable path for partial tiles, unaligned depths and CPUs without NEON.
            for r in m..(m + KERNEL_SIZE).min(rows) {
                for c in n..(n + KERNEL_SIZE).min(cols) {
                    let x_row = &x[r * depth..(r + 1) * depth];
                    let w_row = &w[c * depth..(c + 1) * depth];

                    y[r * cols + c] = dot(x_row, w_row);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_reference_for_full_tiles_edges_and_decode() {
        for (rows, cols, depth) in [(8, 8, 12), (5, 7, 8), (4, 4, 7), (1, 9, 8)] {
            let x: Vec<_> = (0..rows * depth).map(|i| (i % 13) as f32 - 6.).collect();
            let w: Vec<_> = (0..cols * depth).map(|i| (i % 11) as f32 - 5.).collect();
            let mut y = vec![f32::NAN; rows * cols];
            matmul(&x, &w, &mut y, rows, cols, depth);

            for (r, input) in x.chunks(depth).enumerate() {
                for (c, weight) in w.chunks(depth).enumerate() {
                    let expected: f32 = input.iter().zip(weight).map(|(a, b)| a * b).sum();
                    assert_eq!(y[r * cols + c], expected);
                }
            }
        }
    }
}

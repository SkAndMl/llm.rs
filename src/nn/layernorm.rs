pub struct LayerNorm {
    dim: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
    eps: f32,
}

impl LayerNorm {
    pub fn from_weights(weight: Vec<f32>, bias: Vec<f32>, dim: usize, eps: f32) -> Self {
        assert!(weight.len() == dim);
        assert!(bias.len() == dim);

        LayerNorm {
            dim,
            weight,
            bias,
            eps,
        }
    }

    pub fn forward(&self, x: &mut [f32]) {
        assert_eq!(x.len() % self.dim, 0);

        for row in x.chunks_exact_mut(self.dim) {
            let mean = row.iter().sum::<f32>() / self.dim as f32;
            let var = row
                .iter()
                .map(|val| (val - mean) * (val - mean))
                .sum::<f32>()
                / self.dim as f32;

            let inv_std = 1.0 / (var + self.eps).sqrt();

            row.iter_mut()
                .zip(self.weight.iter())
                .zip(self.bias.iter())
                .for_each(|((x, w), b)| {
                    *x = (*x - mean) * inv_std * w + b;
                });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_layernorm_one_token() {
        let dim: usize = 2;
        let weight = vec![1., 2.];
        let bias = vec![3., 4.];

        let mut x = vec![5., 6.];
        let eps = 1e-5;

        let x_norm = vec![2., 6.];

        let ln = LayerNorm::from_weights(weight, bias, dim, eps);

        ln.forward(&mut x);

        x.iter()
            .zip(x_norm.iter())
            .enumerate()
            .for_each(|(i, (x, x_n))| {
                assert!(
                    (x - x_n).abs() < 1e-4,
                    "Mismatch at index: {}, expected: {}, got: {}",
                    i,
                    x_n,
                    x
                );
            });
    }
}

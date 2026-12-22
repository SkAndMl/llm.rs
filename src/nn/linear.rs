use crate::matmul::matmul;

pub struct Linear {
    in_features: usize,
    out_features: usize,
    weights: Vec<f32>,
    bias: Option<Vec<f32>>,
}

impl Linear {
    pub fn from_weights(
        weights: Vec<f32>,
        bias: Option<Vec<f32>>,
        in_features: usize,
        out_features: usize,
    ) -> Self {
        assert!(weights.len() == in_features * out_features);
        match &bias {
            Some(values) => assert!(values.len() == out_features),
            None => {}
        }

        Linear {
            in_features: in_features,
            out_features: out_features,
            weights: weights,
            bias: bias,
        }
    }

    pub fn forward(&self, x: &[f32], n_tokens: usize) -> Vec<f32> {
        assert!(x.len() == n_tokens * self.in_features);
        let mut out = vec![0.0; n_tokens * self.out_features];

        matmul(
            &x,
            &self.weights,
            &mut out,
            n_tokens,
            self.out_features,
            self.in_features,
        );

        if let Some(bias) = &self.bias {
            for row in out.chunks_exact_mut(self.out_features) {
                for (val, b) in row.iter_mut().zip(bias.iter()) {
                    *val += *b;
                }
            }
        }

        out
    }

    pub fn in_features(&self) -> usize {
        self.in_features
    }

    pub fn out_features(&self) -> usize {
        self.out_features
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_linear_forward_without_bias() {
        let in_features = 2;
        let out_features = 3;
        let wts = vec![1., 2., 3., 4., 5., 6.];

        let linear = Linear::from_weights(wts, None, in_features, out_features);

        let n_tokens = 1;
        let x = vec![10., 20.];

        let expected = vec![50., 110., 170.];

        let out = linear.forward(&x, n_tokens);

        assert_eq!(out, expected);
    }

    #[test]
    fn test_linear_forward_with_bias() {
        let in_features = 2;
        let out_features = 3;
        let wts = vec![1., 2., 3., 4., 5., 6.];
        let bias = vec![2., 3., 4.];

        let linear = Linear::from_weights(wts, Some(bias), in_features, out_features);

        let n_tokens = 2;
        let x = vec![10., 20., 15., 30.];

        let expected = vec![52., 113., 174., 77., 168., 259.];

        let out = linear.forward(&x, n_tokens);

        assert_eq!(out, expected);
    }
}

use super::{Linear, activation::gelu};

pub struct MLP {
    c_fc: Linear,
    c_proj: Linear
}

impl MLP {
    pub fn new(c_fc: Linear, c_proj: Linear) -> Self {
        MLP {
            c_fc: c_fc,
            c_proj: c_proj,
        }
    }

    pub fn forward(&self, x: &[f32], n_tokens: usize) -> Vec<f32> {
        let mut x_up = self.c_fc.forward(x, n_tokens);
        gelu(&mut x_up);
        let x_down = self.c_proj.forward(&x_up, n_tokens);

        x_down
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mlp_forward_two_tokens() {
        let c_fc = Linear::from_weights(
            vec![1.0, -1.0, 0.5, 2.0, -2.0, 1.0, 0.0, 1.0],
            Some(vec![0.0, 0.5, -1.0, -0.5]),
            2,
            4,
        );
        let c_proj = Linear::from_weights(
            vec![1.0, 0.5, -1.0, 2.0, -0.5, 1.0, 1.0, 0.0],
            Some(vec![0.1, -0.2]),
            4,
            2,
        );
        let mlp = MLP::new(c_fc, c_proj);
        let x = [1.0, 2.0, -1.0, 0.5];
        let expected = [5.399143, 4.720596, -0.979404, 2.090978];

        let out = mlp.forward(&x, 2);

        assert_eq!(out.len(), expected.len());
        for (i, (actual, expected)) in out.iter().zip(expected.iter()).enumerate() {
            assert!(
                (actual - expected).abs() < 1e-5,
                "output {i}: expected {expected}, got {actual}"
            );
        }
    }
}

use crate::{
    kvcache::LayerCache,
    nn::{Attention, LayerNorm, MLP},
};

pub struct Block {
    ln_1: LayerNorm,
    attn: Attention,
    ln_2: LayerNorm,
    mlp: MLP,
}

impl Block {
    pub fn new(ln_1: LayerNorm, attn: Attention, ln_2: LayerNorm, mlp: MLP) -> Self {
        Block {
            ln_1,
            attn,
            ln_2,
            mlp,
        }
    }

    pub fn forward(&self, x: &mut [f32], n_new: usize, cache: &mut LayerCache, start: usize) {
        let mut h = x.to_vec();
        self.ln_1.forward(&mut h);

        let attn_out = self.attn.forward(&h, n_new, cache, start);
        x.iter_mut().zip(attn_out.iter()).for_each(|(x, y)| {
            *x = *x + *y;
        });

        let mut h = x.to_vec();
        self.ln_2.forward(&mut h);

        let mlp_out = self.mlp.forward(&h, n_new);
        x.iter_mut().zip(mlp_out.iter()).for_each(|(x, y)| {
            *x = *x + *y;
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::{Attention, LayerNorm, Linear, MLP};

    const D: usize = 4;
    const N: usize = 3;
    const HID: usize = 8;

    // f(i) = fn(i * step) * mul, the same generator used for the reference
    fn gen_vec(len: usize, f: fn(f32) -> f32, step: f32, mul: f32) -> Vec<f32> {
        (0..len).map(|i| f(i as f32 * step) * mul).collect()
    }

    fn input() -> Vec<f32> {
        (0..N * D).map(|i| (i as f32 * 0.7 + 1.0).sin()).collect()
    }

    fn block(zero_out_projections: bool) -> Block {
        let z = |v: Vec<f32>| {
            if zero_out_projections {
                vec![0.0; v.len()]
            } else {
                v
            }
        };

        let c_attn = Linear::from_weights(
            gen_vec(3 * D * D, f32::sin, 0.37, 0.5),
            Some(gen_vec(3 * D, f32::cos, 0.11, 0.1)),
            D,
            3 * D,
        );
        let attn_proj = Linear::from_weights(
            z(gen_vec(D * D, f32::cos, 0.53, 0.5)),
            Some(z((0..D).map(|i| i as f32 * 0.05).collect())),
            D,
            D,
        );
        let c_fc = Linear::from_weights(
            gen_vec(HID * D, f32::sin, 0.29, 0.5),
            Some(gen_vec(HID, f32::cos, 0.17, 0.1)),
            D,
            HID,
        );
        let mlp_proj = Linear::from_weights(
            z(gen_vec(D * HID, f32::cos, 0.41, 0.5)),
            Some(z(gen_vec(D, f32::sin, 0.23, 0.1))),
            HID,
            D,
        );

        let ln_1 = LayerNorm::from_weights(
            (0..D).map(|i| 1.0 + 0.1 * i as f32).collect(),
            (0..D).map(|i| 0.05 * i as f32).collect(),
            D,
            1e-5,
        );
        let ln_2 = LayerNorm::from_weights(
            (0..D).map(|i| 1.0 - 0.1 * i as f32).collect(),
            (0..D).map(|i| -0.05 * i as f32).collect(),
            D,
            1e-5,
        );

        Block::new(
            ln_1,
            Attention::new(c_attn, attn_proj, 2),
            ln_2,
            MLP::new(c_fc, mlp_proj),
        )
    }

    #[test]
    fn residual_identity_when_projections_are_zero() {
        let mut x = input();
        let before = x.clone();
        let mut cache = crate::kvcache::KVCache::new(1, N, D);
        block(true).forward(&mut x, N, &mut cache.layers[0], 0);
        assert_eq!(
            x, before,
            "zeroed sublayers must leave the residual stream untouched"
        );
    }

    #[test]
    fn block_matches_reference() {
        let mut x = input();
        let mut cache = crate::kvcache::KVCache::new(1, N, D);
        block(false).forward(&mut x, N, &mut cache.layers[0], 0);
        let expected = [
            0.706812, 0.721337, 1.354260, 0.015506, -0.492785, -1.026660, -0.733032, -0.019868,
            0.547989, 0.871087, 0.923289, 1.211750,
        ];
        for (i, (a, b)) in x.iter().zip(expected.iter()).enumerate() {
            assert!((a - b).abs() < 1e-4, "idx {i}: got {a}, expected {b}");
        }
    }
}

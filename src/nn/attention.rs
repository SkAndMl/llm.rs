use crate::{
    kvcache::LayerCache,
    nn::{Linear, activation::softmax, ops::dot},
};

pub struct Attention {
    c_attn: Linear,
    c_proj: Linear,
    n_heads: usize,
    head_dim: usize,
}

fn head_slice(qkv: &[f32], t: usize, which: usize, h: usize, d: usize, hd: usize) -> &[f32] {
    let start = (t * 3 * d) + (which * d) + (h * hd);
    &qkv[start..start + hd]
}

impl Attention {
    pub fn new(c_attn: Linear, c_proj: Linear, n_heads: usize) -> Self {
        let d = c_proj.in_features();
        assert_eq!(c_attn.out_features(), 3 * d, "c_attn must output 3*d");
        assert_eq!(d % n_heads, 0, "d must divide by n_heads");
        Attention {
            c_attn,
            c_proj,
            n_heads,
            head_dim: d / n_heads,
        }
    }

    pub fn forward(
        &self,
        x: &[f32],
        n_new: usize,
        cache: &mut LayerCache,
        start: usize,
    ) -> Vec<f32> {
        let hd = self.head_dim;
        let d = self.n_heads * self.head_dim;
        let scale = 1.0 / (hd as f32).sqrt();
        let total_tokens = start + n_new;

        let qkv = self.c_attn.forward(x, n_new);
        for i in 0..n_new {
            let row = &qkv[i * 3 * d..(i + 1) * 3 * d];

            let k = &row[d..2 * d];
            let v = &row[2 * d..3 * d];

            let pos = i + start;
            cache.k[pos * d..(pos + 1) * d].copy_from_slice(k);
            cache.v[pos * d..(pos + 1) * d].copy_from_slice(v);
        }

        let mut out = vec![0.0f32; n_new * d];
        let mut scores = vec![0.0f32; total_tokens];

        for h in 0..self.n_heads {
            for i in 0..n_new {
                let pos = start + i;
                let q = head_slice(&qkv, i, 0, h, d, hd);
                for (j, score) in scores[..=pos].iter_mut().enumerate() {
                    let offset = j * d + h * hd;
                    let k = &cache.k[offset..offset + hd];
                    *score = dot(q, k) * scale;
                }
                softmax(&mut scores[..=pos]);

                let o = &mut out[i * d + h * hd..i * d + (h + 1) * hd];
                for (j, &score) in scores[..=pos].iter().enumerate() {
                    let offset = j * d + h * hd;
                    let v = &cache.v[offset..offset + hd];
                    for k in 0..hd {
                        o[k] += score * v[k];
                    }
                }
            }
        }
        self.c_proj.forward(&out, n_new)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_attention_matches_reference() {
        let (d, n) = (4usize, 3usize);
        let wa: Vec<f32> = (0..3 * d * d)
            .map(|i| (i as f32 * 0.37).sin() * 0.5)
            .collect();
        let ba: Vec<f32> = (0..3 * d).map(|i| (i as f32 * 0.11).cos() * 0.1).collect();
        let wp: Vec<f32> = (0..d * d).map(|i| (i as f32 * 0.53).cos() * 0.5).collect();
        let bp: Vec<f32> = (0..d).map(|i| i as f32 * 0.05).collect();
        let x: Vec<f32> = (0..n * d).map(|i| (i as f32 * 0.7 + 1.0).sin()).collect();

        let attn = Attention::new(
            Linear::from_weights(wa, Some(ba), d, 3 * d),
            Linear::from_weights(wp, Some(bp), d, d),
            2,
        );
        let mut cache = crate::kvcache::KVCache::new(1, n, d);
        let out = attn.forward(&x, n, &mut cache.layers[0], 0);
        let qkv = attn.c_attn.forward(&x, n);
        for i in 0..n {
            assert_eq!(
                &cache.layers[0].k[i * d..(i + 1) * d],
                &qkv[i * 3 * d + d..i * 3 * d + 2 * d]
            );
            assert_eq!(
                &cache.layers[0].v[i * d..(i + 1) * d],
                &qkv[i * 3 * d + 2 * d..(i + 1) * 3 * d]
            );
        }
        let expected = [
            0.482505, -0.302206, -0.014796, 0.622055, -0.375071, 0.157579, 0.362757, -0.231902,
            0.541178, -0.253555, -0.124262, 0.687688,
        ];
        for (i, (a, b)) in out.iter().zip(expected.iter()).enumerate() {
            assert!((a - b).abs() < 1e-5, "idx {i}: got {a}, expected {b}");
        }
    }
}

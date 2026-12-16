use std::error::Error;

use crate::{kvcache::KVCache, nn::{Attention, Block, Embedding, LayerNorm, Linear, MLP, ops::dot}, safetensors::{SafeTensors, transpose}};

type Res<T> = Result<T, Box<dyn Error>>;

pub struct Config {
    pub n_layer: usize,
    pub n_head: usize,
    pub d: usize,
    pub vocab: usize,
    pub n_ctx: usize
}

impl Config {
    pub fn gpt2_small() -> Self {
        Config { n_layer:12, n_head: 12, d: 768, vocab: 50257, n_ctx: 1024 }
    }

    pub fn gpt2_large() -> Self {
        Config { n_layer: 36, n_head: 20, d: 1280, vocab: 50257, n_ctx: 1024 }
    }
}

pub struct  Gpt2 {
    cfg: Config,
    wte: Embedding,
    wpe: Embedding,
    blocks: Vec<Block>,
    ln_f: LayerNorm
}

impl Gpt2 {
    pub fn load(path: &str, cfg: Config) -> Res<Self> {
        let st = SafeTensors::load(path)?;
        let d = cfg.d;

        let tensor = |name: &str| -> Res<Vec<f32>> {Ok(st.get(name)?.0)};
        
        let conv1d = |prefix: &str, in_features: usize, out_features: usize| -> Res<Linear> {
            let w = transpose(&tensor(&format!("{prefix}.weight"))?, in_features, out_features);
            let b = tensor(&format!("{prefix}.bias"))?;        
            let linear = Linear::from_weights(w, Some(b), in_features, out_features);
    
            Ok(linear)
        };

        let layer_norm = |prefix: &str| -> Res<LayerNorm> {
            Ok(LayerNorm::from_weights(
                tensor(&format!("{prefix}.weight"))?,
                tensor(&format!("{prefix}.bias"))?,
                d,
                1e-5,
            ))
        };

        let mut blocks = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let p = format!("h.{i}");
            let attn = Attention::new(
                conv1d(&format!("{p}.attn.c_attn"), d, 3 * d)?,
                conv1d(&format!("{p}.attn.c_proj"), d, d)?,
                cfg.n_head,
            );
            let mlp = MLP::new(
                conv1d(&format!("{p}.mlp.c_fc"), d, 4 * d)?,
                conv1d(&format!("{p}.mlp.c_proj"), 4 * d, d)?,
            );

            blocks.push(Block::new(
                layer_norm(&format!("{p}.ln_1"))?, attn,
                layer_norm(&format!("{p}.ln_2"))?, mlp,
            ));
        }

        let wte = Embedding::new(cfg.vocab, d, tensor("wte.weight")?);
        let wpe = Embedding::new(cfg.n_ctx, d, tensor("wpe.weight")?);
        let ln_f = layer_norm("ln_f")?;

        Ok(Gpt2 {cfg, wte, wpe, blocks, ln_f})
    }
}

impl Gpt2 {
    pub fn forward(&self, ids: &[u32], cache: &mut KVCache) -> Vec<f32> {
        let n_new = ids.len();
        let start = cache.len ;
        let d = self.cfg.d;

        assert!(n_new > 0 && n_new + start <= self.cfg.n_ctx);

        let positions: Vec<u32> = (start..start + n_new).map(|i| i as u32).collect();

        let tok_emb = self.wte.forward(ids);
        let pos_emb = self.wpe.forward(&positions);

        let mut x = tok_emb
                            .iter()
                            .zip(pos_emb)
                            .map(|(x, y)| {
                                x + y
                            })
                            .collect::<Vec<f32>>();
        
        for (i, block) in self.blocks.iter().enumerate() {
            block.forward(&mut x, n_new, &mut cache.layers[i], start);
        }

        self.ln_f.forward(&mut x);

        let last_token = &x[(n_new - 1) * d..];
        let mut logits = vec![0.0f32; self.cfg.vocab];

        let linear_weights = self.wte.weights();

        for i in 0..self.cfg.vocab {
            let weight_i = &linear_weights[i * d..(i+1) * d];
            logits[i] = dot(last_token, weight_i);
        }

        cache.update_len(n_new);

        logits
    }

    pub fn generate(&self, ids: &mut Vec<u32>, max_new_tokens: usize, cache: &mut KVCache) -> Vec<u32> {
        
        assert!(max_new_tokens > 0);
        assert!(ids.len() < self.cfg.n_ctx);

        let in_tokens = ids.len();
        let logits = self.forward(ids, cache);
        let (next_token, _) = logits
                                .iter()
                                .enumerate()
                                .fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                                    if v > bv {
                                        (i, v)
                                    } else {
                                        (bi, bv)
                                    }
                                });
        ids.push(next_token as u32);
        
        if next_token == 50256 || ids.len() == self.cfg.n_ctx {
                return ids[in_tokens..].to_vec();
        }

        for _ in 0..max_new_tokens-1 {

            let t = std::time::Instant::now();
            let logits = self.forward(&ids[ids.len()-1..], cache);
            eprintln!("n={:4}  {:.1} ms", ids.len(), t.elapsed().as_secs_f64() * 1000.0);
            let (next_token, _) = logits
                                            .iter()
                                            .enumerate()
                                            .fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                                                if v > bv {
                                                    (i, v)
                                                } else {
                                                    (bi, bv)
                                                }
                                            });
            ids.push(next_token as u32);    

            if next_token == 50256 || ids.len() == self.cfg.n_ctx {
                break;
            }
        }

        ids[in_tokens..].to_vec()
    }

}
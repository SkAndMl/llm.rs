pub struct LayerCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

pub struct KVCache {
    pub layers: Vec<LayerCache>,
    pub len: usize,
}

impl KVCache {
    pub fn new(n_layer: usize, n_ctx: usize, d: usize) -> Self {
        let mut layers = Vec::with_capacity(n_layer);
        for _ in 0..n_layer {
            layers.push(LayerCache {
                k: vec![0.0f32; n_ctx * d],
                v: vec![0.0f32; n_ctx * d],
            });
        }
        KVCache { layers, len: 0 }
    }

    pub fn update_len(&mut self, n: usize) {
        self.len += n;
    }

    pub fn reset_cache(&mut self) {
        self.len = 0;
    }

}

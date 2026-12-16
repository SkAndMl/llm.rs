pub struct Embedding {
    num_embeddings: usize,
    dim: usize,
    weight: Vec<f32>,
}

impl Embedding {
    pub fn new(num_embeddings: usize, dim: usize, weight: Vec<f32>) -> Self {
        assert_eq!(weight.len(), num_embeddings * dim);
        Embedding {
            num_embeddings,
            dim,
            weight,
        }
    }

    pub fn forward(&self, ids: &[u32]) -> Vec<f32> {
        let mut embeddings = Vec::with_capacity(ids.len() * self.dim);

        for id in ids.iter() {
            assert!(*id < (self.num_embeddings as u32));

            let embedding_idx_start = (*id as usize) * (self.dim);
            let embedding_idx_end = embedding_idx_start + self.dim;

            embeddings.extend_from_slice(&self.weight[embedding_idx_start..embedding_idx_end]);
        }

        embeddings
    }

    pub fn weights(&self) -> &[f32] {
        &self.weight
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_embedding() {
        let num_embeddings = 5;
        let dim = 2;
        let weight = vec![1., 2., 3., 4., 5., 6., 7., 8., 9., 10.];

        let embedding_layer = Embedding::new(num_embeddings, dim, weight);

        let ids: Vec<u32> = vec![3, 4, 2];
        let expected_embeddings = vec![7., 8., 9., 10., 5., 6.];
        let got_embeddings = embedding_layer.forward(&ids);

        assert_eq!(
            got_embeddings, expected_embeddings,
            "Expected: {:?}, Got: {:?}",
            expected_embeddings, got_embeddings
        );
    }

    #[test]
    #[should_panic]
    fn test_invalid_ids() {
        let num_embeddings = 5;
        let dim = 2;
        let weight = vec![1., 2., 3., 4., 5., 6., 7., 8., 9., 10.];

        let embedding_layer = Embedding::new(num_embeddings, dim, weight);

        let ids: Vec<u32> = vec![3, 6, 2];
        embedding_layer.forward(&ids);
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());

    let mut acc = [0.0f32; 8];

    let (chunks_a, tail_a) = a.as_chunks::<8>();
    let (chunks_b, tail_b) = b.as_chunks::<8>();

    for (ca, cb) in chunks_a.iter().zip(chunks_b) {
        for i in 0..8 {
            acc[i] += ca[i] * cb[i];
        }
    }

    let mut tail_sum = 0.0f32;
    for (x, y) in tail_a.iter().zip(tail_b.iter()) {
        tail_sum += x * y;
    }

    acc.iter().sum::<f32>() + tail_sum
}

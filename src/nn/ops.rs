pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());

    let mut acc = [0.0f32; 8];

    let chunks_a = a.chunks_exact(8);
    let chunks_b = b.chunks_exact(8);

    let tail_a = chunks_a.remainder();
    let tail_b = chunks_b.remainder();

    for (ca, cb) in chunks_a.zip(chunks_b) {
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

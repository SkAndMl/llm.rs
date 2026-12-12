const SQRT_2_OVER_PI: f32 = 0.7978845608;

pub fn gelu(x: &mut [f32]) {
    x
    .iter_mut()
    .for_each(|x| {
        *x = 0.5 * (*x) * (1.0 + (SQRT_2_OVER_PI * (*x + 0.044715 * (*x).powi(3))).tanh());
    })
}

pub fn softmax(x: &mut [f32]) {
    let mut max_x = x[0];
    for &val in x.iter() {
        if val > max_x {
            max_x = val;
        }
    }

    let denom = x
                    .iter()
                    .map(|val| {
                        (val - max_x).exp()
                    })
                    .sum::<f32>();
    
    x
    .iter_mut()
    .for_each(|val| {
        *val = (*val - max_x).exp() / denom;
    });

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gelu_known_values() {
        let mut zero_vec = vec![0.0];
        let mut one_vec = vec![1.0];
        let mut neg_one_vec = vec![-1.0];

        gelu(&mut zero_vec);
        zero_vec
            .iter()
            .for_each(|x| {
                assert_eq!(*x, 0.0);
            });

        gelu(&mut one_vec);
        one_vec
            .iter()
            .for_each(|x| {
                assert!((*x - 0.841192).abs() < 1e-5, "expected: {}, got: {}", 0.841192, *x);
            });

        gelu(&mut neg_one_vec);
        neg_one_vec
            .iter()
            .for_each(|x| {
                assert!((*x + 0.158808).abs() < 1e-5);
            });
    }


    // [1, 2, 3] → ≈ [0.090031, 0.244728, 0.665241
    #[test]
    fn test_softmax() {
        let mut x_small = vec![1., 2., 3.];
        let mut x_large = vec![1001., 1002., 1003.];
        let expected = vec![0.090031, 0.244728, 0.665241];
       
        softmax(&mut x_small);
        x_small
        .iter()
        .zip(expected.iter())
        .for_each(|(a, b)| {
            assert!((a - b).abs() < 1e-5);
        });

        softmax(&mut x_large);
        x_large
        .iter()
        .zip(expected.iter())
        .for_each(|(a, b)| {
            assert!((a - b).abs() < 1e-5);
        });

    }
}
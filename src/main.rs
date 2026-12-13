use std::error::Error;

use llm::model::Gpt2;
use llm::model::Config;

fn main() -> Result<(), Box<dyn Error>>{
    let model = Gpt2::load("model.safetensors", Config::gpt2_small())?;
    let logits = model.forward(&[15496, 11, 616, 1438, 318]);
    println!("{:?}", &logits[..5]);

    let (best, val) = logits
                        .iter()
                        .enumerate()
                        .fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                            if v > bv {
                                (i, v)
                            } else {
                                (bi, bv)
                            }
                        });
    
    println!("argmax {best} = {val}");
    Ok(())
}

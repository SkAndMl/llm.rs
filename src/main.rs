use std::error::Error;

use llm::model::Gpt2;
use llm::model::Config;

fn main() -> Result<(), Box<dyn Error>>{
    let bpe = tiktoken_rs::r50k_base()?;
    let model = Gpt2::load("model.safetensors", Config::gpt2_small())?;
    let mut ids: Vec<u32> = bpe.encode_with_special_tokens("Hello, my name is");
    let generated_ids = model.generate(&mut ids, 30); 
    let text: String = bpe.decode(&generated_ids)?;
    println!("Generated text: {}", text);
    Ok(())
}

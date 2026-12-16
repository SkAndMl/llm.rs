use std::error::Error;

use llm::kvcache::KVCache;
use llm::model::Gpt2;
use llm::model::Config;

fn main() -> Result<(), Box<dyn Error>> {
    let cfg = Config::gpt2_large();
    let bpe = tiktoken_rs::r50k_base()?;
    let model = Gpt2::load("model-large.safetensors", Config::gpt2_large())?;
    let mut cache = KVCache::new(cfg.n_layer, cfg.n_ctx, cfg.d);

    let mut ids: Vec<u32> = bpe.encode_with_special_tokens("Hello, my name is");
    let generated_ids = model.generate(&mut ids, 30, &mut cache); 
    let text: String = bpe.decode(&generated_ids)?;
    println!("Generated text: {}", text);
    Ok(())
}

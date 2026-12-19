use llm::model::{Gpt2, Config};
use llm::kvcache::KVCache;

use pyo3::prelude::*;
use pyo3::exceptions::{PyRuntimeError, PyValueError};


#[pyclass]
struct LLM {
    model: Gpt2,
    cache: KVCache,
}

#[pymethods]
impl LLM {
    #[new]
    fn new(path: &str, variant: &str) -> PyResult<Self> {
        let cfg = match variant {
            "small" => Config::gpt2_small(),
            "large" => Config::gpt2_large(),
            _ => return Err(PyValueError::new_err(
                "Unsupported model variant"
            )),
        };

        let cache = KVCache::new(
            cfg.n_layer,
            cfg.n_ctx,
            cfg.d,
        );

        let model = Gpt2::load(path, cfg)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        
        Ok(Self {model, cache})

    }

    pub fn forward(&mut self, ids: Vec<u32>) -> Vec<f32> {
        self.model.forward(&ids, &mut self.cache)
    }

    pub fn reset_cache(&mut self) {
        self.cache.reset_cache()
    }

}

#[pymodule]
fn llm_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<LLM>()?;
    Ok(())
}
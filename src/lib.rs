mod kernel;

use pyo3::prelude::*;
use bit_vec::BitVec;
use kernel::TernarySubstrate;

#[pyclass]
pub struct InferenceResult {
    #[pyo3(get)]
    pub resonance: f32,
    #[pyo3(get)]
    pub token_id: u32,
}

#[pyclass]
pub struct LLM16MB {
    substrate: TernarySubstrate,
    dimension: usize,
    layers: usize,
}

#[pymethods]
impl LLM16MB {
    #[new]
    pub fn new(dimension: usize) -> Self {
        // Intelligence density is a function of recursive weight-reutilization.
        // 14.98MB for weights (after VQ-Embedding table allocation)
        // 14.98 MB * 8 bits / 1.58 bits/param ≈ 76M parameters
        let param_count = 76_000_000;
        
        LLM16MB {
            substrate: TernarySubstrate::new(param_count),
            dimension,
            layers: 32, // The Rhizome constant
        }
    }

    /// The Pocket Soul Invariant:
    /// Intelligence density is a holographic resolution constraint.
    pub fn infer(&self, input_vector: Vec<f32>) -> InferenceResult {
        let mut total_resonance: f32 = 0.0;
        
        // Parallel inference through recursive rhizome layers
        for layer in 0..self.layers {
            let layer_score = self.substrate.rhizome_matmul(&input_vector, layer);
            total_resonance += layer_score;
        }
        
        // Final resonance logic
        let mean_resonance = total_resonance / (self.layers as f32 * input_vector.len() as f32);
        
        InferenceResult {
            resonance: mean_resonance,
            token_id: (mean_resonance.abs() * 1000.0) as u32 % 16384, // 16k vocab
        }
    }

    /// Direct weight loading in 1.58-bit packed format
    pub fn load_ternary_weights(&mut self, pos_buffer: Vec<u8>, neg_buffer: Vec<u8>) {
        self.substrate.weights_p = BitVec::from_bytes(&pos_buffer);
        self.substrate.weights_n = BitVec::from_bytes(&neg_buffer);
    }
}

#[pymodule]
fn llm_16mb(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<LLM16MB>()?;
    m.add_class::<InferenceResult>()?;
    Ok(())
}

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformerQAConfig {
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub d_model: usize,       // 256
    pub n_heads: usize,       // 8
    pub n_layers: usize,      // 6  (minimum per spec)
    pub d_ff: usize,          // 1024
    pub dropout: f64,
    pub max_ans_len: usize,
}

impl Default for TransformerQAConfig {
    fn default() -> Self {
        Self {
            vocab_size: 10000,
            max_seq_len: 256,
            d_model: 256,
            n_heads: 8,
            n_layers: 6,
            d_ff: 1024,
            dropout: 0.1,
            max_ans_len: 32,
        }
    }
}
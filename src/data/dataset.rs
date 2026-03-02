use burn::data::dataset::Dataset;
use serde::{Deserialize, Serialize};
use super::tokenizer::SimpleTokenizer;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QASample {
    pub input_ids: Vec<u32>,
    pub label_ids: Vec<u32>,
}

pub struct QADataset {
    pub samples: Vec<QASample>,
}

impl QADataset {
    pub fn new(samples: Vec<QASample>) -> Self { Self { samples } }
    pub fn split(mut self) -> (Self, Self) {
        let split = ((self.samples.len() as f64 * 0.8) as usize).max(1);
        let split = split.min(self.samples.len().saturating_sub(1));
        let val = self.samples.split_off(split);
        (Self { samples: self.samples }, Self { samples: val })
    }
}

impl Dataset<QASample> for QADataset {
    fn get(&self, index: usize) -> Option<QASample> { self.samples.get(index).cloned() }
    fn len(&self) -> usize { self.samples.len() }
}

pub fn generate_qa_pairs(
    context: &str,
    tokenizer: &SimpleTokenizer,
    max_seq_len: usize,
    max_ans_len: usize,
) -> Vec<QASample> {
    let mut samples = Vec::new();

    // Split by lines and tabs (captures table cells too)
    let tokens: Vec<&str> = context
        .split(|c| c == '\n' || c == '\t')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();

    println!("    (found {} text segments)", tokens.len());

    // Window of 2: each segment is question context, next is answer
    for window in tokens.windows(2) {
        let question = format!("what is {}", window[0]);
        let answer = window[1];
        let combined = format!("{} [SEP] {} {}", question, window[0], answer);
        samples.push(QASample {
            input_ids: tokenizer.encode(&combined, max_seq_len),
            label_ids: tokenizer.encode(answer, max_ans_len),
        });
    }

    // Also add single-segment samples with the full context
    for segment in &tokens {
        if segment.split_whitespace().count() > 2 {
            let question = format!("tell me about {}", segment);
            let combined = format!("{} [SEP] {}", question, context);
            samples.push(QASample {
                input_ids: tokenizer.encode(&combined, max_seq_len),
                label_ids: tokenizer.encode(segment, max_ans_len),
            });
        }
    }

    samples
}

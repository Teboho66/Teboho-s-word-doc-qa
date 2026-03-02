use burn::{
    module::Module,
    nn::{
        transformer::{TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput},
        Linear, LinearConfig,
    },
    tensor::{backend::Backend, Tensor},
};
use super::{config::TransformerQAConfig, embeddings::TransformerEmbeddings};

#[derive(Module, Debug)]
pub struct TransformerQAModel<B: Backend> {
    pub embeddings: TransformerEmbeddings<B>,
    pub encoder: TransformerEncoder<B>,
    pub output_proj: Linear<B>,
    pub vocab_size: usize,
}

impl<B: Backend> TransformerQAModel<B> {
    pub fn new(cfg: &TransformerQAConfig, device: &B::Device) -> Self {
        let encoder_cfg = TransformerEncoderConfig::new(
            cfg.d_model,
            cfg.d_ff,
            cfg.n_heads,
            cfg.n_layers,
        )
        .with_dropout(cfg.dropout);

        Self {
            embeddings: TransformerEmbeddings::new(
                device,
                cfg.vocab_size,
                cfg.max_seq_len,
                cfg.d_model,
                cfg.dropout,
            ),
            encoder: encoder_cfg.init(device),
            output_proj: LinearConfig::new(cfg.d_model, cfg.vocab_size).init(device),
            vocab_size: cfg.vocab_size,
        }
    }

    /// Forward pass: returns logits [batch, seq, vocab_size]
    pub fn forward(&self, input_ids: Tensor<B, 2, burn::tensor::Int>) -> Tensor<B, 3> {
        let x = self.embeddings.forward(input_ids);
        let encoder_input = TransformerEncoderInput::new(x);
        let encoded = self.encoder.forward(encoder_input);
        self.output_proj.forward(encoded)
    }

    /// Forward for training with cross-entropy loss
    pub fn forward_train(
        &self,
        input_ids: Tensor<B, 2, burn::tensor::Int>,
        labels: Tensor<B, 2, burn::tensor::Int>,
    ) -> Tensor<B, 1> {
        use burn::nn::loss::CrossEntropyLossConfig;

        let logits = self.forward(input_ids);
        let [batch, _seq, vocab] = logits.dims();

        // Take first max_ans_len tokens of output for answer prediction
        let ans_len = labels.dims()[1];
        let logits_ans = logits.slice([0..batch, 0..ans_len, 0..vocab]);

        let loss_fn = CrossEntropyLossConfig::new().init(&logits_ans.device());
        let logits_flat = logits_ans.reshape([batch * ans_len, vocab]);
        let labels_flat = labels.reshape([batch * ans_len]);

        loss_fn.forward(logits_flat, labels_flat)
    }
}
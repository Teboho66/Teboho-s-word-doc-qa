use burn::{
    module::Module,
    nn::{Embedding, EmbeddingConfig, Dropout, DropoutConfig, LayerNorm, LayerNormConfig},
    tensor::{backend::Backend, Tensor},
};

#[derive(Module, Debug)]
pub struct TransformerEmbeddings<B: Backend> {
    pub token_embed: Embedding<B>,
    pub pos_embed: Embedding<B>,
    pub norm: LayerNorm<B>,
    pub dropout: Dropout,
    pub max_seq_len: usize,
}

impl<B: Backend> TransformerEmbeddings<B> {
    pub fn new(
        device: &B::Device,
        vocab_size: usize,
        max_seq_len: usize,
        d_model: usize,
        dropout: f64,
    ) -> Self {
        Self {
            token_embed: EmbeddingConfig::new(vocab_size, d_model).init(device),
            pos_embed: EmbeddingConfig::new(max_seq_len, d_model).init(device),
            norm: LayerNormConfig::new(d_model).init(device),
            dropout: DropoutConfig::new(dropout).init(),
            max_seq_len,
        }
    }

    pub fn forward(&self, input_ids: Tensor<B, 2, burn::tensor::Int>) -> Tensor<B, 3> {
        let [batch, seq] = input_ids.dims();
        let positions = Tensor::<B, 1, burn::tensor::Int>::arange(0..seq as i64, &input_ids.device())
            .unsqueeze::<2>()
            .expand([batch, seq]);

        let tok = self.token_embed.forward(input_ids);
        let pos = self.pos_embed.forward(positions);
        let x = tok + pos;
        let x = self.norm.forward(x);
        self.dropout.forward(x)
    }
}
use burn::{
    record::{CompactRecorder, Recorder},
    tensor::{Int, Tensor},
};
use burn::tensor::backend::{Backend, AutodiffBackend};
use burn::prelude::Module;
use crate::data::tokenizer::SimpleTokenizer;
use crate::model::{config::TransformerQAConfig, transformer::TransformerQAModel};

pub fn answer_question<B: AutodiffBackend>(
    checkpoint_dir: &str,
    question: &str,
    device: &<B as Backend>::Device,
) -> String {
    let cfg: TransformerQAConfig = serde_json::from_str(
        &std::fs::read_to_string(format!("{}/config.json", checkpoint_dir))
            .expect("No config.json")
    ).unwrap();
    let tokenizer = SimpleTokenizer::load(&format!("{}/vocab.json", checkpoint_dir)).unwrap();
    let ckpt = find_latest_checkpoint(checkpoint_dir);
    println!("  Loading checkpoint: {}", ckpt);
    let record = CompactRecorder::new()
        .load(ckpt.as_str().into(), device)
        .expect("Cannot load checkpoint");
    let model = TransformerQAModel::<B>::new(&cfg, device).load_record(record);
    let input_ids = tokenizer.encode(question, cfg.max_seq_len);
    let data: Vec<i64> = input_ids.iter().map(|&x| x as i64).collect();
    let input = Tensor::<B, 1, Int>::from_data(
        burn::tensor::TensorData::new(data, [cfg.max_seq_len]),
        device,
    ).unsqueeze::<2>();
    let logits = model.forward(input);
    let [_, seq, vocab] = logits.dims();
    let ans_len = cfg.max_ans_len.min(seq);
    let pred = logits.slice([0..1, 0..ans_len, 0..vocab]).argmax(2).squeeze::<1>();
    let ids: Vec<u32> = pred.to_data().iter::<i64>().map(|x| x as u32).collect();
    let answer = tokenizer.decode(&ids);
    if answer.trim().is_empty() { "No answer found.".to_string() } else { answer }
}

fn find_latest_checkpoint(dir: &str) -> String {
    let mut ckpts: Vec<String> = std::fs::read_dir(dir).unwrap()
        .flatten()
        .map(|e| e.path().display().to_string())
        .filter(|p| p.contains("checkpoint_epoch_"))
        .collect();
    ckpts.sort();
    ckpts.last().cloned().expect("No checkpoints found")
}

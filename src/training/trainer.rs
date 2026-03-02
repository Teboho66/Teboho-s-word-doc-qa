use burn::{
    optim::{AdamConfig, GradientsParams, Optimizer},
    record::{CompactRecorder, Recorder},
    tensor::{Int, Tensor},
};

use burn::tensor::backend::{Backend, AutodiffBackend};
use burn::prelude::{Module, ElementConversion};
use burn::data::dataset::Dataset;

use crate::data::{
    loader::load_all_documents,
    tokenizer::SimpleTokenizer,
    dataset::{generate_qa_pairs, QADataset, QASample},
};
use crate::model::{config::TransformerQAConfig, transformer::TransformerQAModel};
use super::metrics::TrainingMetrics;

const MAX_SEQ_LEN: usize = 256;
const MAX_ANS_LEN: usize = 32;
const BATCH_SIZE: usize = 8;
const EPOCHS: usize = 20;
const LEARNING_RATE: f64 = 1e-4;

pub fn run_training<B: AutodiffBackend>(docs_dir: &str, checkpoint_dir: &str, device: &<B as Backend>::Device) {
    println!("\n Loading documents from: {}", docs_dir);
    let documents = load_all_documents(docs_dir);
    if documents.is_empty() {
        eprintln!("No .docx files found in {}", docs_dir);
        std::process::exit(1);
    }

    println!("\n Building vocabulary...");
    let texts: Vec<String> = documents.iter().map(|(_, t)| t.clone()).collect();
    let mut tokenizer = SimpleTokenizer::new();
    tokenizer.build_vocab(&texts);

    println!("\n Generating training samples...");
    let mut all_samples = Vec::new();
    for (_, text) in &documents {
        let samples = generate_qa_pairs(text, &tokenizer, MAX_SEQ_LEN, MAX_ANS_LEN);
        println!("  Generated {} samples", samples.len());
        all_samples.extend(samples);
    }
    println!("  Total samples: {}", all_samples.len());

    if all_samples.is_empty() {
        eprintln!("No training samples generated. Check your documents.");
        std::process::exit(1);
    }

    let dataset = QADataset::new(all_samples);
    let (train_set, val_set) = dataset.split();
    println!("  Train: {} | Val: {}", train_set.len(), val_set.len());

    let cfg = TransformerQAConfig {
        vocab_size: tokenizer.vocab_size,
        ..Default::default()
    };
    println!("\n Model config: {:?}", cfg);
    let mut model = TransformerQAModel::<B>::new(&cfg, device);

    let optim_cfg = AdamConfig::new().with_epsilon(1e-8);
    let mut optim = optim_cfg.init::<B, TransformerQAModel<B>>();

    std::fs::create_dir_all(checkpoint_dir).expect("Cannot create checkpoint dir");
    tokenizer.save(&format!("{}/vocab.json", checkpoint_dir)).expect("Cannot save vocab");
    let config_json = serde_json::to_string(&cfg).unwrap();
    std::fs::write(format!("{}/config.json", checkpoint_dir), config_json).unwrap();

    println!("\n Training for {} epochs...\n", EPOCHS);

    for epoch in 1..=EPOCHS {
        let train_loss = train_epoch::<B>(&mut model, &train_set, &mut optim, BATCH_SIZE, device);
        let val_loss = eval_epoch::<B>(&model, &val_set, BATCH_SIZE, device);

        let metrics = TrainingMetrics {
            epoch,
            train_loss,
            val_loss,
            train_acc: 1.0 / (1.0 + train_loss),
            val_acc: 1.0 / (1.0 + val_loss),
        };
        metrics.print();

        if epoch % 5 == 0 || epoch == EPOCHS {
            let ckpt_path = format!("{}/checkpoint_epoch_{}", checkpoint_dir, epoch);
            CompactRecorder::new()
                .record(model.clone().into_record(), ckpt_path.as_str().into())
                .expect("Failed to save checkpoint");
            println!("  Checkpoint saved: {}", ckpt_path);
        }
    }
}

fn samples_to_tensors<B: Backend>(
    batch: &[QASample],
    device: &<B as Backend>::Device,
) -> (Tensor<B, 2, Int>, Tensor<B, 2, Int>) {
    let batch_size = batch.len();
    let seq_len = batch[0].input_ids.len();
    let ans_len = batch[0].label_ids.len();

    let input_data: Vec<i64> = batch.iter()
        .flat_map(|s| s.input_ids.iter().map(|&x| x as i64))
        .collect();
    let label_data: Vec<i64> = batch.iter()
        .flat_map(|s| s.label_ids.iter().map(|&x| x as i64))
        .collect();

    let inputs = Tensor::<B, 1, Int>::from_data(
        burn::tensor::TensorData::new(input_data, [batch_size * seq_len]),
        device,
    ).reshape([batch_size, seq_len]);

    let labels = Tensor::<B, 1, Int>::from_data(
        burn::tensor::TensorData::new(label_data, [batch_size * ans_len]),
        device,
    ).reshape([batch_size, ans_len]);

    (inputs, labels)
}

fn train_epoch<B: AutodiffBackend>(
    model: &mut TransformerQAModel<B>,
    dataset: &QADataset,
    optim: &mut impl Optimizer<TransformerQAModel<B>, B>,
    batch_size: usize,
    device: &<B as Backend>::Device,
) -> f64 {
    use burn::data::dataset::Dataset;
    let n = dataset.len();
    let mut total_loss = 0.0f64;
    let mut n_batches = 0;

    for start in (0..n).step_by(batch_size) {
        let end = (start + batch_size).min(n);
        let batch: Vec<QASample> = (start..end)
            .filter_map(|i| dataset.get(i))
            .collect();
        if batch.is_empty() { continue; }

        let (inputs, labels) = samples_to_tensors::<B>(&batch, device);
        let loss = model.forward_train(inputs, labels);
        let loss_val: f64 = loss.clone().into_scalar().elem::<f64>();

        let grads = loss.backward();
        let grads = GradientsParams::from_grads(grads, model);
        *model = optim.step(LEARNING_RATE, model.clone(), grads);

        total_loss += loss_val;
        n_batches += 1;
    }

    if n_batches > 0 { total_loss / n_batches as f64 } else { 0.0 }
}

fn eval_epoch<B: Backend>(
    model: &TransformerQAModel<B>,
    dataset: &QADataset,
    batch_size: usize,
    device: &<B as Backend>::Device,
) -> f64 {
    use burn::data::dataset::Dataset;
    let n = dataset.len();
    let mut total_loss = 0.0f64;
    let mut n_batches = 0;

    for start in (0..n).step_by(batch_size) {
        let end = (start + batch_size).min(n);
        let batch: Vec<QASample> = (start..end)
            .filter_map(|i| dataset.get(i))
            .collect();
        if batch.is_empty() { continue; }

        let (inputs, labels) = samples_to_tensors::<B>(&batch, device);
        let loss = model.forward_train(inputs, labels);
        let loss_val: f64 = loss.into_scalar().elem::<f64>();
        total_loss += loss_val;
        n_batches += 1;
    }

    if n_batches > 0 { total_loss / n_batches as f64 } else { 0.0 }
}

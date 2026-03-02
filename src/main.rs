mod data;
mod model;
mod training;
mod inference;

use std::env;
use burn::backend::NdArray;
use burn::backend::ndarray::NdArrayDevice;

type MyBackend = burn::backend::Autodiff<NdArray>;

fn main() {
    let args: Vec<String> = env::args().collect();
    let usage = "Usage:\n  word-doc-qa train <docs_dir> <checkpoint_dir>\n  word-doc-qa ask <checkpoint_dir> \"<question>\"";

    if args.len() < 2 {
        eprintln!("{}", usage);
        std::process::exit(1);
    }

    let device = NdArrayDevice::Cpu;

    match args[1].as_str() {
        "train" => {
            if args.len() < 4 { eprintln!("{}", usage); std::process::exit(1); }
            println!("Starting training pipeline...");
            training::trainer::run_training::<MyBackend>(&args[2], &args[3], &device);
            println!("Training complete. Checkpoints saved to: {}", args[3]);
        }
        "ask" => {
            if args.len() < 4 { eprintln!("{}", usage); std::process::exit(1); }
            println!("Question: {}", args[3]);
            let answer = inference::qa::answer_question::<MyBackend>(&args[2], &args[3], &device);
            println!("Answer: {}", answer);
        }
        _ => { eprintln!("Unknown command.\n{}", usage); std::process::exit(1); }
    }
}

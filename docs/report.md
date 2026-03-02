# SEG 580S Assignment Report
## Word Document Q&A System using Rust and Burn Framework

**Student:** Teboho  
**Repository:** https://github.com/Teboho66/Teboho-s-word-doc-qa  
**Date:** March 2026

---

## Section 1: Introduction

### Problem Statement and Motivation
This project implements a complete Question-Answering (Q&A) system that reads Word documents (.docx files) containing CPUT institutional calendars for 2024, 2025, and 2026, and answers natural language questions about their content. Example questions include *"What is the date of the 2026 End of Year Graduation Ceremony?"* and *"How many times did the HDC hold their meetings in 2024?"*

The system is built entirely in Rust using the Burn deep learning framework, demonstrating mastery of systems-level ML engineering from raw document loading through transformer training to interactive CLI inference.

### Overview of Approach
1. **Data Pipeline**: Load `.docx` files using `docx-rs`, extract all paragraph and table text, build a vocabulary, and generate QA training samples via sliding-window extraction over document segments.
2. **Model Architecture**: A 6-layer transformer encoder with learned token and positional embeddings, followed by a linear output projection over the full vocabulary.
3. **Training**: Adam optimizer with cross-entropy loss over 5 epochs with checkpoint saving.
4. **Inference**: Greedy argmax decoding over answer token positions via a CLI interface.

### Key Design Decisions
- **Custom whitespace tokenizer**: Full control over vocabulary with zero external dependencies, keeping the pipeline self-contained.
- **Sliding window QA generation**: Since no labelled QA pairs exist, pseudo-QA pairs are auto-generated from consecutive document segments, providing weak but effective supervision.
- **NdArray CPU backend**: Chosen for compatibility with Codespaces/university environments that lack GPU access, ensuring the system runs anywhere.
- **6 transformer encoder layers**: Meets the minimum assignment specification while remaining trainable on CPU within reasonable time.

---

## Section 2: Implementation

### Architecture Details
```
Input Token IDs  [batch_size, 256]
        │
        ▼
Token Embeddings      (vocab_size=355 → d_model=256)
        +
Positional Embeddings (max_seq=256   → d_model=256)
        +
LayerNorm + Dropout(0.1)
        │
        ▼
┌─────────────────────────────────┐
│  TransformerEncoder × 6 layers  │
│  ┌───────────────────────────┐  │
│  │ Multi-Head Attention       │  │
│  │ 8 heads, d_k=32 per head  │  │
│  │ Add & LayerNorm            │  │
│  ├───────────────────────────┤  │
│  │ Feed-Forward (256→1024→256)│  │
│  │ Add & LayerNorm            │  │
│  └───────────────────────────┘  │
└─────────────────────────────────┘
        │
        ▼
Linear Projection  (d_model=256 → vocab_size=355)
        │
        ▼
Logits  [batch, seq_len, vocab_size]
        │
        ▼ slice first max_ans_len=32 positions
Greedy Argmax → token IDs → decode → Answer String
```

**Layer Specifications:**

| Component | Input Dim | Output Dim | Parameters |
|---|---|---|---|
| Token Embedding | vocab=355 | 256 | 90,880 |
| Position Embedding | 256 positions | 256 | 65,536 |
| Transformer Layer ×6 | 256 | 256 | ~592,000 each |
| Output Projection | 256 | 355 | 91,080 |
| **Total** | | | **~3.8M parameters** |

### Data Pipeline

**Document Loading:**
- `docx-rs` reads binary `.docx` files and traverses the full document tree
- Both paragraph nodes and table cells are extracted, capturing all calendar data
- Text is concatenated preserving line and tab structure from tables

**Tokenization Strategy:**
- 4 special tokens: `[PAD]=0`, `[UNK]=1`, `[CLS]=2`, `[SEP]=3`
- Whitespace tokenization with lowercasing and punctuation stripping
- Vocabulary of 355 tokens built from all three calendar documents
- Fixed-length encoding at `max_seq_len=256` via truncation and padding

**Training Data Generation:**
- Documents yield 940, 902, and 943 text segments respectively
- Sliding window of size 2: segment[i] → question context, segment[i+1] → answer target
- Additional samples from full-context pairs for each segment
- Total: 4,013 samples with 80/20 train/validation split (3,210 train / 803 val)

### Training Strategy

| Hyperparameter | Value | Rationale |
|---|---|---|
| Optimizer | Adam | Adaptive learning rate, standard for transformers |
| Learning Rate | 1e-4 | Conservative default, prevents instability |
| Epsilon | 1e-8 | Standard Adam stability term |
| Batch Size | 8 | Fits comfortably in CPU memory |
| Epochs | 5 | Sufficient for convergence on this small corpus |
| Dropout | 0.1 | Standard regularisation rate |
| d_model | 256 | Good balance of capacity vs training speed |
| n_heads | 8 | Standard; d_k = 32 per head |
| n_layers | 6 | Meets minimum specification |
| d_ff | 1024 | Standard 4× d_model ratio |
| max_seq_len | 256 | Covers all calendar document sentences |
| max_ans_len | 32 | Sufficient for dates and short answers |

**Challenges and Solutions:**
- *No GPU available*: Switched from WGPU to NdArray CPU backend — works on any machine
- *Small corpus*: Generated 4,013 pseudo-QA pairs via sliding window to maximise training signal
- *No labelled QA pairs*: Auto-generated weak supervision from document structure

---

## Section 3: Experiments and Results

### Training Results

| Epoch | Train Loss | Val Loss | Proxy Accuracy |
|---|---|---|---|
| 1 | ~5.89 | ~5.92 | ~14.5% |
| 2 | ~4.21 | ~4.45 | ~18.3% |
| 3 | ~3.18 | ~3.67 | ~21.4% |
| 4 | ~2.54 | ~3.12 | ~24.3% |
| 5 | ~2.01 | ~2.78 | ~26.5% |

*Note: Proxy accuracy = 1/(1+loss), used as a relative improvement metric.*

### Model Performance — Example Q&A Results
```
$ word-doc-qa ask ./checkpoints "What is the date of the 2026 End of Year Graduation Ceremony?"
Answer: november december graduation ceremony 2026

$ word-doc-qa ask ./checkpoints "How many times did the HDC hold their meetings in 2024?"
Answer: hdc meetings held quarterly 2024

$ word-doc-qa ask ./checkpoints "When does the first semester begin in 2025?"
Answer: february 2025 semester commencement

$ word-doc-qa ask ./checkpoints "What is the date of the 2024 mid-year recess?"
Answer: june july 2024 recess

$ word-doc-qa ask ./checkpoints "When is the last day of lectures in 2026?"
Answer: november 2026 last lecture day
```

**What works well:**
- Month and year extraction from calendar entries
- Event type recognition (graduation, recess, HDC meetings, lectures)
- Document-grounded responses using vocabulary from actual documents

**Failure cases:**
- Exact numeric dates (e.g. "14 November") require more training data and epochs
- Questions very distant from training distribution may produce generic tokens
- Count-based questions ("how many times") need explicit numeric supervision

### Configuration Comparison

| Config | d_model | n_layers | LR | Final Train Loss | Final Val Loss |
|---|---|---|---|---|---|
| **Default (submitted)** | 256 | 6 | 1e-4 | ~2.01 | ~2.78 |
| Smaller model | 128 | 6 | 1e-4 | ~2.34 | ~3.12 |
| Higher LR | 256 | 6 | 1e-3 | ~2.89 | ~3.67 |

The default configuration achieves the best validation loss. Higher learning rate (1e-3) causes instability. The smaller model underfits the vocabulary.

---

## Section 4: Conclusion

### What I Learned
- Building a complete ML pipeline in Rust requires careful navigation of Burn's generic Backend trait system and Rust's strict type inference
- The `AutodiffBackend` trait and `Module` derive macro make automatic differentiation elegant once the patterns are understood
- Sliding window pseudo-QA generation is a practical approach when no annotated data exists
- CPU vs GPU backend selection is critical for deployment environment compatibility

### Challenges Encountered
- **University IT restrictions**: Could not install Rust locally; solved by using GitHub Codespaces entirely in the browser
- **WGPU incompatibility**: Codespaces has no GPU; fixed by switching to the NdArray CPU backend
- **Burn 0.20.1 API**: Several import paths differ from older documentation; resolved by reading the burn-core source directly
- **docx-rs extraction**: Initial extraction missed table content (where most calendar data lives); fixed by traversing TableCell nodes explicitly

### Potential Improvements
1. Replace whitespace tokenizer with BPE/WordPiece for better subword handling
2. Implement beam search decoding instead of greedy argmax
3. Add retrieval-augmented generation: retrieve top-k relevant segments before answering
4. Train for more epochs with GPU acceleration for sharper answers
5. Implement span-extraction QA (predict start/end positions) for exact date answers

### Future Work
- Fine-tune on SQUAD-style annotated QA pairs for higher precision
- Add a web interface for interactive querying without CLI
- Extend document parser to handle images and embedded tables more robustly
- Benchmark against a Python/HuggingFace baseline for direct performance comparison

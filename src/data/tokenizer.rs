/// Simple whitespace tokenizer with vocabulary building
pub struct SimpleTokenizer {
    pub vocab: std::collections::HashMap<String, u32>,
    pub id_to_token: Vec<String>,
    pub vocab_size: usize,
}

impl SimpleTokenizer {
    pub const PAD_ID: u32 = 0;
    pub const UNK_ID: u32 = 1;
    pub const CLS_ID: u32 = 2;
    pub const SEP_ID: u32 = 3;

    pub fn new() -> Self {
        let mut vocab = std::collections::HashMap::new();
        let mut id_to_token = Vec::new();
        for (i, tok) in ["[PAD]", "[UNK]", "[CLS]", "[SEP]"].iter().enumerate() {
            vocab.insert(tok.to_string(), i as u32);
            id_to_token.push(tok.to_string());
        }
        Self { vocab, id_to_token, vocab_size: 4 }
    }

    pub fn build_vocab(&mut self, texts: &[String]) {
        for text in texts {
            for word in text.split_whitespace() {
                let word = word.to_lowercase();
                let word = word.trim_matches(|c: char| !c.is_alphanumeric());
                if !word.is_empty() && !self.vocab.contains_key(word) {
                    let id = self.id_to_token.len() as u32;
                    self.vocab.insert(word.to_string(), id);
                    self.id_to_token.push(word.to_string());
                }
            }
        }
        self.vocab_size = self.id_to_token.len();
        println!("  📚 Vocabulary size: {}", self.vocab_size);
    }

    pub fn encode(&self, text: &str, max_len: usize) -> Vec<u32> {
        let mut ids = vec![Self::CLS_ID];
        for word in text.split_whitespace().take(max_len - 2) {
            let word = word.to_lowercase();
            let word = word.trim_matches(|c: char| !c.is_alphanumeric());
            let id = self.vocab.get(word).copied().unwrap_or(Self::UNK_ID);
            ids.push(id);
        }
        ids.push(Self::SEP_ID);
        while ids.len() < max_len {
            ids.push(Self::PAD_ID);
        }
        ids.truncate(max_len);
        ids
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        ids.iter()
            .filter(|&&id| id > 3)
            .map(|&id| self.id_to_token.get(id as usize).cloned().unwrap_or("[UNK]".into()))
            .collect::<Vec<_>>()
            .join(" ")
    }

    pub fn save(&self, path: &str) -> Result<(), Box<dyn std::error::Error>> {
        let json = serde_json::to_string(&self.id_to_token)?;
        std::fs::write(path, json)?;
        Ok(())
    }

    pub fn load(path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let json = std::fs::read_to_string(path)?;
        let id_to_token: Vec<String> = serde_json::from_str(&json)?;
        let mut vocab = std::collections::HashMap::new();
        for (i, tok) in id_to_token.iter().enumerate() {
            vocab.insert(tok.clone(), i as u32);
        }
        let vocab_size = id_to_token.len();
        Ok(Self { vocab, id_to_token, vocab_size })
    }
}
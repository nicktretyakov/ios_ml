use anyhow::Result;
use candle_core::{DType, Device, IndexOp, Tensor, D};
use candle_nn::{
    embedding, linear, lstm, loss, ops, AdamW, Embedding, Linear, Module, Optimizer, ParamsAdamW,
    VarBuilder, VarMap, LSTM, RNN,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;

const SEQ_LEN: usize = 128;
const EMBED_DIM: usize = 32;
const HIDDEN_DIM: usize = 64;

#[derive(Serialize, Deserialize)]
struct ModelConfig {
    vocab_size: usize,
    embed_dim: usize,
    hidden_dim: usize,
    num_classes: usize,
    seq_len: usize,
}

struct StickerClassifier {
    embedding: Embedding,
    lstm: LSTM,
    fc: Linear,
}

impl StickerClassifier {
    fn new(cfg: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        let embedding = embedding(cfg.vocab_size, cfg.embed_dim, vb.pp("emb"))?;
        let lstm = lstm(cfg.embed_dim, cfg.hidden_dim, Default::default(), vb.pp("lstm"))?;
        let fc = linear(cfg.hidden_dim, cfg.num_classes, vb.pp("fc"))?;
        Ok(Self { embedding, lstm, fc })
    }

    fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let embedded = self.embedding.forward(input_ids)?;
        let states = self.lstm.seq(&embedded)?;
        let last_state = states
            .last()
            .ok_or_else(|| anyhow::anyhow!("Empty LSTM sequence"))?;
        let logits = self.fc.forward(last_state.h())?;
        Ok(logits)
    }
}

fn tokenize(text: &str, vocab: &HashMap<String, u32>) -> Vec<u32> {
    let mut tokens: Vec<u32> = text
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(|word| *vocab.get(word).unwrap_or(&1))
        .collect();

    tokens.truncate(SEQ_LEN);
    tokens.resize(SEQ_LEN, 0);
    tokens
}

fn main() -> Result<()> {
    let device = Device::Cpu;

    let stickers = vec![
        "wave_hi".to_string(),
        "laugh_cry".to_string(),
        "thumbs_up".to_string(),
        "heart_eyes".to_string(),
        "thinking".to_string(),
    ];

    let dataset = vec![
        ("привет как дела", 0usize),
        ("приветствую всех в чате", 0),
        ("добрый день привет", 0),
        ("хаха очень смешно", 1),
        ("ахаха насмешил до слез", 1),
        ("ржу не могу смех", 1),
        ("отлично супер молодец", 2),
        ("согласен круто сделано", 2),
        ("классная идея одобряю", 2),
        ("люблю тебя обожаю", 3),
        ("какая красота восторг", 3),
        ("сердечко милота супер", 3),
        ("хм надо подумать", 4),
        ("не уверен сложный вопрос", 4),
        ("давай решим позже подумаем", 4),
    ];

    let mut vocab: HashMap<String, u32> = HashMap::new();
    vocab.insert("[PAD]".to_string(), 0);
    vocab.insert("[UNK]".to_string(), 1);

    let mut next_id = 2u32;
    for (text, _) in &dataset {
        for word in text
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|s| !s.is_empty())
        {
            if !vocab.contains_key(word) {
                vocab.insert(word.to_string(), next_id);
                next_id += 1;
            }
        }
    }

    let batch_size = dataset.len();
    let mut x_data = Vec::with_capacity(batch_size * SEQ_LEN);
    let mut y_data = Vec::with_capacity(batch_size);

    for (text, label) in &dataset {
        x_data.extend(tokenize(text, &vocab));
        y_data.push(*label as u32);
    }

    let x_tensor = Tensor::from_vec(x_data, (batch_size, SEQ_LEN), &device)?;
    let y_tensor = Tensor::from_vec(y_data, batch_size, &device)?;

    let config = ModelConfig {
        vocab_size: vocab.len(),
        embed_dim: EMBED_DIM,
        hidden_dim: HIDDEN_DIM,
        num_classes: stickers.len(),
        seq_len: SEQ_LEN,
    };

    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let model = StickerClassifier::new(&config, vb)?;

    let mut opt = AdamW::new(
        varmap.all_vars(),
        ParamsAdamW {
            lr: 0.01,
            ..Default::default()
        },
    )?;

    println!("Запуск обучения на чистом Rust (Candle)...");
    for epoch in 1..=150 {
        let logits = model.forward(&x_tensor)?;
        let loss = loss::cross_entropy(&logits, &y_tensor)?;
        opt.backward_step(&loss)?;

        if epoch % 30 == 0 || epoch == 1 {
            println!("Epoch {:3}/150 | Loss: {:.4}", epoch, loss.to_scalar::<f32>()?);
        }
    }

    fs::create_dir_all("exported_model")?;
    varmap.save("exported_model/model.safetensors")?;
    fs::write("exported_model/vocab.json", serde_json::to_string_pretty(&vocab)?)?;
    fs::write("exported_model/stickers.json", serde_json::to_string_pretty(&stickers)?)?;
    fs::write("exported_model/config.json", serde_json::to_string_pretty(&config)?)?;

    let test_text = "привет супер";
    let test_tokens = tokenize(test_text, &vocab);
    let test_input = Tensor::from_vec(test_tokens, (1, SEQ_LEN), &device)?;
    let probs = ops::softmax(&model.forward(&test_input)?, D::Minus1)?.i(0)?;
    let probs_vec: Vec<f32> = probs.to_vec1()?;

    let (best_idx, best_prob) = probs_vec
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap();

    println!(
        "\nТест: \"{}\" -> стикер: {} ({:.1}%)",
        test_text,
        stickers[best_idx],
        best_prob * 100.0
    );
    println!("Артефакты сохранены в папку exported_model/");

    Ok(())
}

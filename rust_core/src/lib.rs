use anyhow::{anyhow, Result};
use candle_core::{DType, Device, IndexOp, Tensor, D};
use candle_nn::{embedding, linear, lstm, ops, Embedding, Linear, Module, VarBuilder, LSTM, RNN};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::fs;
use std::os::raw::c_char;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

#[derive(Serialize, Deserialize)]
struct Message {
    id: u32,
    content: String,
    sender: String,
}

#[derive(Serialize, Deserialize)]
struct ModelConfig {
    vocab_size: usize,
    embed_dim: usize,
    hidden_dim: usize,
    num_classes: usize,
    seq_len: usize,
}

#[derive(Serialize)]
struct StickerPrediction {
    sticker_id: String,
    confidence: f32,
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
        let last_state = states.last().ok_or_else(|| anyhow!("Empty LSTM sequence"))?;
        let logits = self.fc.forward(last_state.h())?;
        Ok(logits)
    }
}

struct StickerEngine {
    model: StickerClassifier,
    vocab: HashMap<String, u32>,
    stickers: Vec<String>,
    seq_len: usize,
    device: Device,
}

impl StickerEngine {
    fn load(dir: &Path) -> Result<Self> {
        let device = Device::Cpu;

        let config_str = fs::read_to_string(dir.join("config.json"))?;
        let config: ModelConfig = serde_json::from_str(&config_str)?;

        let vocab_str = fs::read_to_string(dir.join("vocab.json"))?;
        let vocab: HashMap<String, u32> = serde_json::from_str(&vocab_str)?;

        let stickers_str = fs::read_to_string(dir.join("stickers.json"))?;
        let stickers: Vec<String> = serde_json::from_str(&stickers_str)?;

        let weights_path = dir.join("model.safetensors");
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[weights_path], DType::F32, &device)?
        };

        let model = StickerClassifier::new(&config, vb)?;

        Ok(Self {
            model,
            vocab,
            stickers,
            seq_len: config.seq_len,
            device,
        })
    }

    fn tokenize(&self, text: &str) -> Vec<u32> {
        let mut tokens: Vec<u32> = text
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|s| !s.is_empty())
            .map(|word| *self.vocab.get(word).unwrap_or(&1))
            .collect();

        tokens.truncate(self.seq_len);
        tokens.resize(self.seq_len, 0);
        tokens
    }

    fn predict(&self, text: &str, threshold: f32, top_k: usize) -> Result<Vec<StickerPrediction>> {
        let tokens = self.tokenize(text);
        let input = Tensor::from_vec(tokens, (1, self.seq_len), &self.device)?;
        let logits = self.model.forward(&input)?;
        let probs = ops::softmax(&logits, D::Minus1)?.i(0)?;
        let probs_vec: Vec<f32> = probs.to_vec1()?;

        let mut scored: Vec<(usize, f32)> = probs_vec
            .into_iter()
            .enumerate()
            .filter(|(_, prob)| *prob >= threshold)
            .collect();

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let results = scored
            .into_iter()
            .take(top_k)
            .filter_map(|(idx, prob)| {
                self.stickers.get(idx).map(|id| StickerPrediction {
                    sticker_id: id.clone(),
                    confidence: prob,
                })
            })
            .collect();

        Ok(results)
    }
}

static ENGINE: OnceLock<Mutex<Option<StickerEngine>>> = OnceLock::new();

fn global_engine() -> &'static Mutex<Option<StickerEngine>> {
    ENGINE.get_or_init(|| Mutex::new(None))
}

#[no_mangle]
pub extern "C" fn process_message_json(json_input: *const c_char) -> *mut c_char {
    if json_input.is_null() {
        return std::ptr::null_mut();
    }

    let c_str = unsafe { CStr::from_ptr(json_input) };
    let json_str = match c_str.to_str() {
        Ok(s) => s,
        Err(_) => return std::ptr::null_mut(),
    };

    let msg: Message = match serde_json::from_str(json_str) {
        Ok(m) => m,
        Err(_) => return std::ptr::null_mut(),
    };

    let result = format!("Processed by Rust: {} from {}", msg.content, msg.sender);
    match CString::new(result) {
        Ok(c_res) => c_res.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "C" fn init_sticker_model(model_dir_path: *const c_char) -> bool {
    if model_dir_path.is_null() {
        return false;
    }

    let dir_str = match unsafe { CStr::from_ptr(model_dir_path) }.to_str() {
        Ok(s) => s,
        Err(_) => return false,
    };

    match StickerEngine::load(Path::new(dir_str)) {
        Ok(engine) => {
            if let Ok(mut guard) = global_engine().lock() {
                *guard = Some(engine);
                return true;
            }
            false
        }
        Err(_) => false,
    }
}

#[no_mangle]
pub extern "C" fn recommend_stickers_json(text_input: *const c_char, threshold: f32) -> *mut c_char {
    if text_input.is_null() {
        return std::ptr::null_mut();
    }

    let text = match unsafe { CStr::from_ptr(text_input) }.to_str() {
        Ok(s) => s,
        Err(_) => return std::ptr::null_mut(),
    };

    let guard = match global_engine().lock() {
        Ok(g) => g,
        Err(_) => return std::ptr::null_mut(),
    };

    let engine = match guard.as_ref() {
        Some(e) => e,
        None => return std::ptr::null_mut(),
    };

    let predictions = match engine.predict(text, threshold, 3) {
        Ok(preds) => preds,
        Err(_) => return std::ptr::null_mut(),
    };

    let json = match serde_json::to_string(&predictions) {
        Ok(j) => j,
        Err(_) => return std::ptr::null_mut(),
    };

    match CString::new(json) {
        Ok(c_str) => c_str.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "C" fn free_rust_string(s: *mut c_char) {
    unsafe {
        if !s.is_null() {
            let _ = CString::from_raw(s);
        }
    }
}

use crate::config::EncoderConfig;
use crate::error::Result;
use crate::tensor::{Autograd, Tensor};
use std::collections::HashMap;

pub struct TextEncoder {
    config: EncoderConfig,
    token_embedding: Tensor,
    position_embedding: Tensor,
    layers: Vec<TransformerLayer>,
    vocab: HashMap<String, u32>,
    reverse_vocab: HashMap<u32, String>,
}

struct TransformerLayer {
    self_attention: MultiHeadAttention,
    feed_forward: FeedForward,
    layer_norm1: LayerNorm,
    layer_norm2: LayerNorm,
}

struct MultiHeadAttention {
    num_heads: usize,
    head_dim: usize,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
}

struct FeedForward {
    w1: Tensor,
    w2: Tensor,
}

struct LayerNorm {
    gamma: Tensor,
    beta: Tensor,
    eps: f32,
}

impl TextEncoder {
    pub fn new(config: EncoderConfig) -> Self {
        let semantic_dim = config.semantic_dim;
        let vocab_size = config.vocab_size;
        let max_seq_len = config.max_seq_len;
        
        let token_embedding = Tensor::xavier_init(vec![vocab_size, semantic_dim]);
        let position_embedding = Tensor::xavier_init(vec![max_seq_len, semantic_dim]);
        
        let num_layers = 6;
        let num_heads = 8;
        let head_dim = semantic_dim / num_heads;
        let ff_dim = semantic_dim * 4;
        
        let layers: Vec<TransformerLayer> = (0..num_layers)
            .map(|_| {
                let self_attention = MultiHeadAttention {
                    num_heads,
                    head_dim,
                    wq: Tensor::xavier_init(vec![semantic_dim, semantic_dim]),
                    wk: Tensor::xavier_init(vec![semantic_dim, semantic_dim]),
                    wv: Tensor::xavier_init(vec![semantic_dim, semantic_dim]),
                    wo: Tensor::xavier_init(vec![semantic_dim, semantic_dim]),
                };
                
                let feed_forward = FeedForward {
                    w1: Tensor::xavier_init(vec![semantic_dim, ff_dim]),
                    w2: Tensor::xavier_init(vec![ff_dim, semantic_dim]),
                };
                
                let layer_norm1 = LayerNorm {
                    gamma: Tensor::ones(vec![semantic_dim]),
                    beta: Tensor::zeros(vec![semantic_dim]),
                    eps: 1e-5,
                };
                
                let layer_norm2 = LayerNorm {
                    gamma: Tensor::ones(vec![semantic_dim]),
                    beta: Tensor::zeros(vec![semantic_dim]),
                    eps: 1e-5,
                };
                
                TransformerLayer {
                    self_attention,
                    feed_forward,
                    layer_norm1,
                    layer_norm2,
                }
            })
            .collect();
        
        Self {
            config,
            token_embedding,
            position_embedding,
            layers,
            vocab: HashMap::new(),
            reverse_vocab: HashMap::new(),
        }
    }

    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        let words: Vec<&str> = text.split_whitespace().collect();
        words
            .iter()
            .map(|&word| {
                *self.vocab.get(word).unwrap_or(&0)
            })
            .collect()
    }

    pub fn detokenize(&self, tokens: &[u32]) -> String {
        tokens
            .iter()
            .filter_map(|&t| self.reverse_vocab.get(&t).map(|s| s.as_str()))
            .collect::<Vec<_>>()
            .join(" ")
    }

    pub fn add_to_vocab(&mut self, word: &str) -> u32 {
        if let Some(&id) = self.vocab.get(word) {
            return id;
        }
        
        let id = self.vocab.len() as u32;
        self.vocab.insert(word.to_string(), id);
        self.reverse_vocab.insert(id, word.to_string());
        id
    }

    pub fn encode(&self, tokens: &[u32]) -> Result<Tensor> {
        let seq_len = tokens.len().min(self.config.max_seq_len);
        
        let mut embeddings = Vec::with_capacity(seq_len);
        for (i, &token) in tokens.iter().take(seq_len).enumerate() {
            let token_emb = self.get_token_embedding(token);
            let pos_emb = self.get_position_embedding(i);
            
            let combined = crate::tensor::ops::add(&token_emb, &pos_emb)?;
            embeddings.push(combined);
        }
        
        let mut hidden = crate::tensor::ops::concat(
            &embeddings.iter().map(|e| e as &Tensor).collect::<Vec<_>>(),
            0,
        )?;
        
        for layer in &self.layers {
            hidden = self.forward_layer(&hidden, layer)?;
        }
        
        Ok(hidden)
    }

    fn get_token_embedding(&self, token: u32) -> Tensor {
        let token = token as usize;
        if token >= self.config.vocab_size {
            return Tensor::zeros(vec![self.config.semantic_dim]);
        }
        
        let start = token * self.config.semantic_dim;
        let end = start + self.config.semantic_dim;
        
        let data = self.token_embedding.data()[start..end].to_vec();
        Tensor::from_data(vec![self.config.semantic_dim], data, self.token_embedding.dtype())
    }

    fn get_position_embedding(&self, pos: usize) -> Tensor {
        if pos >= self.config.max_seq_len {
            return Tensor::zeros(vec![self.config.semantic_dim]);
        }
        
        let start = pos * self.config.semantic_dim;
        let end = start + self.config.semantic_dim;
        
        let data = self.position_embedding.data()[start..end].to_vec();
        Tensor::from_data(vec![self.config.semantic_dim], data, self.position_embedding.dtype())
    }

    fn forward_layer(&self, hidden: &Tensor, layer: &TransformerLayer) -> Result<Tensor> {
        let normed = self.layer_norm(hidden, &layer.layer_norm1)?;
        
        let attn_out = self.multi_head_attention(&normed, &layer.self_attention)?;
        
        let residual = crate::tensor::ops::add(hidden, &attn_out)?;
        
        let normed2 = self.layer_norm(&residual, &layer.layer_norm2)?;
        
        let ff_out = self.feed_forward(&normed2, &layer.feed_forward)?;
        
        crate::tensor::ops::add(&residual, &ff_out)
    }

    fn layer_norm(&self, x: &Tensor, ln: &LayerNorm) -> Result<Tensor> {
        let normalized = crate::tensor::ops::layer_norm(x, ln.eps)?;
        
        let gamma_expanded = ln.gamma.reshape(vec![1, self.config.semantic_dim])?;
        let beta_expanded = ln.beta.reshape(vec![1, self.config.semantic_dim])?;
        
        let scaled = crate::tensor::ops::mul(&normalized, &gamma_expanded)?;
        crate::tensor::ops::add(&scaled, &beta_expanded)
    }

    fn multi_head_attention(&self, x: &Tensor, attn: &MultiHeadAttention) -> Result<Tensor> {
        let seq_len = x.shape()[0];
        let dim = x.shape()[1];
        
        let q = crate::tensor::ops::matmul(x, &attn.wq)?;
        let k = crate::tensor::ops::matmul(x, &attn.wk)?;
        let v = crate::tensor::ops::matmul(x, &attn.wv)?;
        
        let head_dim = attn.head_dim;
        let num_heads = attn.num_heads;
        
        let scale = 1.0 / (head_dim as f32).sqrt();
        
        let mut outputs = Vec::with_capacity(num_heads);
        
        for h in 0..num_heads {
            let start = h * head_dim;
            let end = start + head_dim;
            
            let q_h = self.slice_last_dim(&q, start, end)?;
            let k_h = self.slice_last_dim(&k, start, end)?;
            let v_h = self.slice_last_dim(&v, start, end)?;
            
            let k_t = k_h.transpose()?;
            let scores = crate::tensor::ops::matmul(&q_h, &k_t)?;
            
            let scores_scaled = scores * scale;
            let attn_weights = crate::tensor::ops::softmax(&scores_scaled, 1)?;
            
            let head_out = crate::tensor::ops::matmul(&attn_weights, &v_h)?;
            outputs.push(head_out);
        }
        
        let concat = crate::tensor::ops::concat(&outputs.iter().collect::<Vec<_>>(), 1)?;
        
        crate::tensor::ops::matmul(&concat, &attn.wo)
    }

    fn slice_last_dim(&self, tensor: &Tensor, start: usize, end: usize) -> Result<Tensor> {
        let shape = tensor.shape();
        let seq_len = shape[0];
        let dim = shape[1];
        
        if end > dim {
            return Err(crate::error::Error::Tensor("Slice out of bounds".into()));
        }
        
        let slice_len = end - start;
        let mut data = Vec::with_capacity(seq_len * slice_len);
        
        for i in 0..seq_len {
            let row_start = i * dim + start;
            let row_end = i * dim + end;
            data.extend_from_slice(&tensor.data()[row_start..row_end]);
        }
        
        Ok(Tensor::from_data(vec![seq_len, slice_len], data, tensor.dtype()))
    }

    fn feed_forward(&self, x: &Tensor, ff: &FeedForward) -> Result<Tensor> {
        let hidden = crate::tensor::ops::matmul(x, &ff.w1)?;
        let activated = crate::tensor::ops::gelu(&hidden);
        crate::tensor::ops::matmul(&activated, &ff.w2)
    }

    pub fn get_semantic_vector(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let encoded = self.encode(tokens)?;
        
        let seq_len = encoded.shape()[0];
        let dim = encoded.shape()[1];
        
        let mut mean_vec = vec![0.0; dim];
        for i in 0..seq_len {
            for j in 0..dim {
                mean_vec[j] += encoded.data()[i * dim + j];
            }
        }
        
        for j in 0..dim {
            mean_vec[j] /= seq_len as f32;
        }
        
        Ok(mean_vec)
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn semantic_dim(&self) -> usize {
        self.config.semantic_dim
    }
}

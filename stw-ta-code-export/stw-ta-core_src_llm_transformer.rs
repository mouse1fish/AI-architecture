use crate::error::Result;
use crate::llm::attention::MultiHeadAttention;
use crate::llm::embedding::{PositionalEncoding, TokenEmbedding};
use crate::tensor::{Tensor, TensorOps};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LLMConfig {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub ff_dim: usize,
    pub max_seq_len: usize,
    pub dropout: f32,
}

impl Default for LLMConfig {
    fn default() -> Self {
        Self {
            vocab_size: 10000,
            hidden_dim: 256,
            num_layers: 4,
            num_heads: 4,
            ff_dim: 512,
            max_seq_len: 512,
            dropout: 0.1,
        }
    }
}

impl LLMConfig {
    pub fn small() -> Self {
        Self {
            vocab_size: 5000,
            hidden_dim: 128,
            num_layers: 2,
            num_heads: 2,
            ff_dim: 256,
            max_seq_len: 256,
            dropout: 0.1,
        }
    }

    pub fn medium() -> Self {
        Self {
            vocab_size: 10000,
            hidden_dim: 256,
            num_layers: 4,
            num_heads: 4,
            ff_dim: 512,
            max_seq_len: 512,
            dropout: 0.1,
        }
    }
}

pub struct SimpleLLM {
    config: LLMConfig,
    token_embedding: TokenEmbedding,
    position_encoding: PositionalEncoding,
    layers: Vec<TransformerBlock>,
    output_projection: Tensor,
    layer_norm: Tensor,
}

struct TransformerBlock {
    attention: MultiHeadAttention,
    attention_norm: LayerNorm,
    ff_norm: LayerNorm,
    ff_linear1: Tensor,
    ff_linear2: Tensor,
}

struct LayerNorm {
    weight: Tensor,
    bias: Tensor,
    eps: f32,
}

impl LayerNorm {
    fn new(hidden_dim: usize) -> Self {
        Self {
            weight: Tensor::ones(&[hidden_dim]),
            bias: Tensor::zeros(&[hidden_dim]),
            eps: 1e-5,
        }
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mean = crate::tensor::ops::mean(x, Some(-1))?;
        let var = {
            let diff = crate::tensor::ops::sub(x, &mean)?;
            let squared = crate::tensor::ops::mul(&diff, &diff)?;
            crate::tensor::ops::mean(&squared, Some(-1))?
        };
        
        let mut normalized = crate::tensor::ops::sub(x, &mean)?;
        
        let var_data = var.data();
        let mut sqrt_var = Vec::with_capacity(var_data.len());
        for &v in var_data {
            sqrt_var.push((v + self.eps).sqrt());
        }
        let sqrt_var_tensor = Tensor::from_data(var.shape(), sqrt_var, x.dtype());
        
        normalized = crate::tensor::ops::div(&normalized, &sqrt_var_tensor)?;
        normalized = crate::tensor::ops::mul(&normalized, &self.weight)?;
        crate::tensor::ops::add(&normalized, &self.bias)
    }
}

impl TransformerBlock {
    fn new(config: &LLMConfig) -> Self {
        let attention = MultiHeadAttention::new(
            config.hidden_dim,
            config.num_heads,
            config.dropout,
        );
        
        let attention_norm = LayerNorm::new(config.hidden_dim);
        let ff_norm = LayerNorm::new(config.hidden_dim);
        
        let ff_linear1 = Tensor::xavier_init(vec![config.hidden_dim, config.ff_dim]);
        let ff_linear2 = Tensor::xavier_init(vec![config.ff_dim, config.hidden_dim]);
        
        Self {
            attention,
            attention_norm,
            ff_norm,
            ff_linear1,
            ff_linear2,
        }
    }

    fn forward(&self, x: &Tensor, mask: Option<&[bool]>) -> Result<Tensor> {
        let normed = self.attention_norm.forward(x)?;
        let attn_out = self.attention.forward(&normed, &normed, &normed, mask)?;
        let x = crate::tensor::ops::add(x, &attn_out)?;
        
        let normed = self.ff_norm.forward(&x)?;
        let ff_out = self.feed_forward(&normed)?;
        crate::tensor::ops::add(&x, &ff_out)
    }

    fn feed_forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut hidden = crate::tensor::ops::matmul(x, &self.ff_linear1)?;
        hidden = gelu(&hidden);
        crate::tensor::ops::matmul(&hidden, &self.ff_linear2)
    }
}

fn gelu(x: &Tensor) -> Tensor {
    let data = x.data();
    let result: Vec<f32> = data
        .iter()
        .map(|&v| {
            let cdf = 0.5 * (1.0 + (2.0 / std::f32::consts::PI).sqrt() * (v * 0.044715 + v).tanh());
            v * cdf
        })
        .collect();
    Tensor::from_data(x.shape(), result, x.dtype())
}

impl SimpleLLM {
    pub fn new(config: LLMConfig) -> Self {
        let token_embedding = TokenEmbedding::new(config.vocab_size, config.hidden_dim);
        let position_encoding = PositionalEncoding::new(config.max_seq_len, config.hidden_dim);
        
        let layers: Vec<TransformerBlock> = (0..config.num_layers)
            .map(|_| TransformerBlock::new(&config))
            .collect();
        
        let output_projection = Tensor::xavier_init(vec![config.hidden_dim, config.vocab_size]);
        let layer_norm = Tensor::ones(&[config.hidden_dim]);
        
        Self {
            config,
            token_embedding,
            position_encoding,
            layers,
            output_projection,
            layer_norm,
        }
    }

    pub fn forward(&self, token_ids: &[u32]) -> Result<Tensor> {
        let seq_len = token_ids.len();
        
        let mut x = self.token_embedding.forward(token_ids)?;
        x = self.position_encoding.forward(&x, 0)?;
        
        let mask = create_causal_mask(seq_len);
        
        for layer in &self.layers {
            x = layer.forward(&x, Some(&mask))?;
        }
        
        crate::tensor::ops::matmul(&x, &self.output_projection)
    }

    pub fn generate(&self, prompt_tokens: &[u32], max_new_tokens: usize, temperature: f32) -> Result<Vec<u32>> {
        let mut tokens = prompt_tokens.to_vec();
        
        for _ in 0..max_new_tokens {
            let context_len = tokens.len().min(self.config.max_seq_len);
            let context: Vec<u32> = tokens[tokens.len() - context_len..].to_vec();
            
            let logits = self.forward(&context)?;
            
            let last_logits = {
                let data = logits.data();
                let start = (context_len - 1) * self.config.vocab_size;
                let end = start + self.config.vocab_size;
                data[start..end].to_vec()
            };
            
            let next_token = sample_token(&last_logits, temperature);
            tokens.push(next_token);
            
            if next_token == 0 || tokens.len() >= self.config.max_seq_len {
                break;
            }
        }
        
        Ok(tokens)
    }

    pub fn hidden_dim(&self) -> usize {
        self.config.hidden_dim
    }

    pub fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }
}

fn create_causal_mask(seq_len: usize) -> Vec<bool> {
    let mut mask = vec![true; seq_len * seq_len];
    for i in 0..seq_len {
        for j in 0..seq_len {
            if j > i {
                mask[i * seq_len + j] = false;
            }
        }
    }
    mask
}

fn sample_token(logits: &[f32], temperature: f32) -> u32 {
    let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    
    let exp_sum: f32 = logits
        .iter()
        .map(|&l| ((l - max_logit) / temperature).exp())
        .sum();
    
    let probs: Vec<f32> = logits
        .iter()
        .map(|&l| ((l - max_logit) / temperature).exp() / exp_sum)
        .collect();
    
    let mut rng = rand::thread_rng();
    let r: f32 = rng.gen();
    
    let mut cumsum = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        cumsum += p;
        if r < cumsum {
            return i as u32;
        }
    }
    
    (probs.len() - 1) as u32
}

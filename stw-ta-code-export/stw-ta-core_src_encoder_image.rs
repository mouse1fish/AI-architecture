use crate::config::EncoderConfig;
use crate::error::Result;
use crate::formats::ASVGFormat;
use crate::tensor::Tensor;

pub struct ImageEncoder {
    config: EncoderConfig,
    patch_embedding: Tensor,
    position_embedding: Tensor,
    layers: Vec<ImageTransformerLayer>,
}

struct ImageTransformerLayer {
    self_attention: ImageMultiHeadAttention,
    feed_forward: ImageFeedForward,
    layer_norm1: ImageLayerNorm,
    layer_norm2: ImageLayerNorm,
}

struct ImageMultiHeadAttention {
    num_heads: usize,
    head_dim: usize,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
}

struct ImageFeedForward {
    w1: Tensor,
    w2: Tensor,
}

struct ImageLayerNorm {
    gamma: Tensor,
    beta: Tensor,
    eps: f32,
}

impl ImageEncoder {
    pub fn new(config: EncoderConfig) -> Self {
        let patch_size = config.image_patch_size;
        let embed_dim = config.image_embed_dim;
        let semantic_dim = config.semantic_dim;
        
        let patch_embedding = Tensor::xavier_init(vec![patch_size * patch_size * 3, embed_dim]);
        
        let max_patches = 256;
        let position_embedding = Tensor::xavier_init(vec![max_patches, embed_dim]);
        
        let num_layers = 4;
        let num_heads = 8;
        let head_dim = embed_dim / num_heads;
        let ff_dim = embed_dim * 4;
        
        let layers: Vec<ImageTransformerLayer> = (0..num_layers)
            .map(|_| {
                let self_attention = ImageMultiHeadAttention {
                    num_heads,
                    head_dim,
                    wq: Tensor::xavier_init(vec![embed_dim, embed_dim]),
                    wk: Tensor::xavier_init(vec![embed_dim, embed_dim]),
                    wv: Tensor::xavier_init(vec![embed_dim, embed_dim]),
                    wo: Tensor::xavier_init(vec![embed_dim, embed_dim]),
                };
                
                let feed_forward = ImageFeedForward {
                    w1: Tensor::xavier_init(vec![embed_dim, ff_dim]),
                    w2: Tensor::xavier_init(vec![ff_dim, embed_dim]),
                };
                
                let layer_norm1 = ImageLayerNorm {
                    gamma: Tensor::ones(vec![embed_dim]),
                    beta: Tensor::zeros(vec![embed_dim]),
                    eps: 1e-5,
                };
                
                let layer_norm2 = ImageLayerNorm {
                    gamma: Tensor::ones(vec![embed_dim]),
                    beta: Tensor::zeros(vec![embed_dim]),
                    eps: 1e-5,
                };
                
                ImageTransformerLayer {
                    self_attention,
                    feed_forward,
                    layer_norm1,
                    layer_norm2,
                }
            })
            .collect();
        
        Self {
            config,
            patch_embedding,
            position_embedding,
            layers,
        }
    }

    pub fn encode_image(&self, pixels: &[u8], width: usize, height: usize) -> Result<Tensor> {
        let patch_size = self.config.image_patch_size;
        
        let num_patches_w = width / patch_size;
        let num_patches_h = height / patch_size;
        let num_patches = num_patches_w * num_patches_h;
        
        let mut patches = Vec::with_capacity(num_patches);
        
        for py in 0..num_patches_h {
            for px in 0..num_patches_w {
                let mut patch_data = Vec::with_capacity(patch_size * patch_size * 3);
                
                for dy in 0..patch_size {
                    for dx in 0..patch_size {
                        let x = px * patch_size + dx;
                        let y = py * patch_size + dy;
                        let idx = (y * width + x) * 3;
                        
                        if idx + 2 < pixels.len() {
                            patch_data.push(pixels[idx] as f32 / 255.0);
                            patch_data.push(pixels[idx + 1] as f32 / 255.0);
                            patch_data.push(pixels[idx + 2] as f32 / 255.0);
                        } else {
                            patch_data.push(0.0);
                            patch_data.push(0.0);
                            patch_data.push(0.0);
                        }
                    }
                }
                
                patches.push(patch_data);
            }
        }
        
        let mut embeddings = Vec::with_capacity(num_patches);
        for (i, patch) in patches.iter().enumerate() {
            let patch_tensor = Tensor::from_data(
                vec![patch_size * patch_size * 3],
                patch.clone(),
                crate::config::DataType::Float32,
            );
            
            let embedded = crate::tensor::ops::matmul(
                &patch_tensor.reshape(vec![1, patch_size * patch_size * 3])?,
                &self.patch_embedding,
            )?;
            
            let pos_emb = self.get_position_embedding(i);
            let combined = crate::tensor::ops::add(&embedded, &pos_emb)?;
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

    fn get_position_embedding(&self, pos: usize) -> Tensor {
        if pos >= 256 {
            return Tensor::zeros(vec![1, self.config.image_embed_dim]);
        }
        
        let start = pos * self.config.image_embed_dim;
        let end = start + self.config.image_embed_dim;
        
        let data = self.position_embedding.data()[start..end].to_vec();
        Tensor::from_data(vec![1, self.config.image_embed_dim], data, self.position_embedding.dtype())
    }

    fn forward_layer(&self, hidden: &Tensor, layer: &ImageTransformerLayer) -> Result<Tensor> {
        let normed = self.layer_norm(hidden, &layer.layer_norm1)?;
        
        let attn_out = self.multi_head_attention(&normed, &layer.self_attention)?;
        
        let residual = crate::tensor::ops::add(hidden, &attn_out)?;
        
        let normed2 = self.layer_norm(&residual, &layer.layer_norm2)?;
        
        let ff_out = self.feed_forward(&normed2, &layer.feed_forward)?;
        
        crate::tensor::ops::add(&residual, &ff_out)
    }

    fn layer_norm(&self, x: &Tensor, ln: &ImageLayerNorm) -> Result<Tensor> {
        let normalized = crate::tensor::ops::layer_norm(x, ln.eps)?;
        
        let gamma_expanded = ln.gamma.reshape(vec![1, self.config.image_embed_dim])?;
        let beta_expanded = ln.beta.reshape(vec![1, self.config.image_embed_dim])?;
        
        let scaled = crate::tensor::ops::mul(&normalized, &gamma_expanded)?;
        crate::tensor::ops::add(&scaled, &beta_expanded)
    }

    fn multi_head_attention(&self, x: &Tensor, attn: &ImageMultiHeadAttention) -> Result<Tensor> {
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

    fn feed_forward(&self, x: &Tensor, ff: &ImageFeedForward) -> Result<Tensor> {
        let hidden = crate::tensor::ops::matmul(x, &ff.w1)?;
        let activated = crate::tensor::ops::gelu(&hidden);
        crate::tensor::ops::matmul(&activated, &ff.w2)
    }

    pub fn extract_asvg(&self, pixels: &[u8], width: usize, height: usize) -> Result<ASVGFormat> {
        let encoded = self.encode_image(pixels, width, height)?;
        
        let mut asvg = ASVGFormat::new();
        
        let semantic = self.detect_semantic_content(&encoded);
        asvg.global_semantic = semantic;
        
        let elements = self.detect_elements(&encoded, width, height);
        for element in elements {
            asvg.add_element(element);
        }
        
        Ok(asvg)
    }

    fn detect_semantic_content(&self, encoded: &Tensor) -> String {
        "abstract scene representation".to_string()
    }

    fn detect_elements(
        &self,
        encoded: &Tensor,
        width: usize,
        height: usize,
    ) -> Vec<crate::formats::ASVGElement> {
        use crate::formats::{ASVGColor, ASVGElement, ASVGGeometry};
        
        vec![
            ASVGElement {
                id: 0,
                label: "main object".to_string(),
                geometry: ASVGGeometry::rectangle(
                    width as f32 * 0.25,
                    height as f32 * 0.25,
                    width as f32 * 0.5,
                    height as f32 * 0.5,
                ),
                color: ASVGColor::gray(),
                stroke_width: 2.0,
            },
        ]
    }

    pub fn get_semantic_vector(&self, pixels: &[u8], width: usize, height: usize) -> Result<Vec<f32>> {
        let encoded = self.encode_image(pixels, width, height)?;
        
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
}

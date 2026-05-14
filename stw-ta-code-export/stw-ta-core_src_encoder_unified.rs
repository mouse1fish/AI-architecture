use crate::config::EncoderConfig;
use crate::encoder::{ImageEncoder, SpatialEncoder, TextEncoder};
use crate::error::Result;
use crate::formats::{ASVGFormat, LS3DFormat};
use crate::tensor::Tensor;
use std::sync::Arc;
use tokio::sync::RwLock;

pub struct SemanticSpace {
    config: EncoderConfig,
    text_encoder: Arc<RwLock<TextEncoder>>,
    image_encoder: Arc<RwLock<ImageEncoder>>,
    spatial_encoder: Arc<RwLock<SpatialEncoder>>,
    projection_layers: ProjectionLayers,
}

struct ProjectionLayers {
    text_to_unified: Tensor,
    image_to_unified: Tensor,
    spatial_to_unified: Tensor,
}

impl SemanticSpace {
    pub fn new(config: EncoderConfig) -> Self {
        let semantic_dim = config.semantic_dim;
        
        let text_encoder = Arc::new(RwLock::new(TextEncoder::new(config.clone())));
        let image_encoder = Arc::new(RwLock::new(ImageEncoder::new(config.clone())));
        let spatial_encoder = Arc::new(RwLock::new(SpatialEncoder::new(config.clone())));
        
        let projection_layers = ProjectionLayers {
            text_to_unified: Tensor::xavier_init(vec![semantic_dim, semantic_dim]),
            image_to_unified: Tensor::xavier_init(vec![semantic_dim, semantic_dim]),
            spatial_to_unified: Tensor::xavier_init(vec![semantic_dim, semantic_dim]),
        };
        
        Self {
            config,
            text_encoder,
            image_encoder,
            spatial_encoder,
            projection_layers,
        }
    }

    pub async fn encode_text(&self, text: &str) -> Result<Vec<f32>> {
        let encoder = self.text_encoder.read().await;
        let tokens = encoder.tokenize(text);
        let semantic = encoder.get_semantic_vector(&tokens)?;
        self.project_text_to_unified(&semantic)
    }

    pub async fn encode_image(&self, pixels: &[u8], width: usize, height: usize) -> Result<Vec<f32>> {
        let encoder = self.image_encoder.read().await;
        let semantic = encoder.get_semantic_vector(pixels, width, height)?;
        self.project_image_to_unified(&semantic)
    }

    pub async fn encode_asvg(&self, asvg: &ASVGFormat) -> Result<Vec<f32>> {
        let text = &asvg.global_semantic;
        self.encode_text(text).await
    }

    pub async fn encode_ls3d(&self, scene: &LS3DFormat) -> Result<Vec<f32>> {
        let encoder = self.spatial_encoder.read().await;
        let semantic = encoder.get_semantic_vector(scene)?;
        self.project_spatial_to_unified(&semantic)
    }

    fn project_text_to_unified(&self, vector: &[f32]) -> Result<Vec<f32>> {
        self.project(vector, &self.projection_layers.text_to_unified)
    }

    fn project_image_to_unified(&self, vector: &[f32]) -> Result<Vec<f32>> {
        self.project(vector, &self.projection_layers.image_to_unified)
    }

    fn project_spatial_to_unified(&self, vector: &[f32]) -> Result<Vec<f32>> {
        self.project(vector, &self.projection_layers.spatial_to_unified)
    }

    fn project(&self, vector: &[f32], weights: &Tensor) -> Result<Vec<f32>> {
        let input = Tensor::from_data(
            vec![1, vector.len()],
            vector.to_vec(),
            crate::config::DataType::Float32,
        );
        
        let output = crate::tensor::ops::matmul(&input, weights)?;
        Ok(output.data().to_vec())
    }

    pub fn compute_similarity(a: &[f32], b: &[f32]) -> f32 {
        if a.len() != b.len() || a.is_empty() {
            return 0.0;
        }
        
        let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        
        if norm_a == 0.0 || norm_b == 0.0 {
            return 0.0;
        }
        
        dot / (norm_a * norm_b)
    }

    pub async fn find_similar(
        &self,
        query: &[f32],
        candidates: &[Vec<f32>],
        top_k: usize,
    ) -> Vec<(usize, f32)> {
        let mut results: Vec<(usize, f32)> = candidates
            .iter()
            .enumerate()
            .map(|(i, c)| (i, Self::compute_similarity(query, c)))
            .collect();
        
        results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        results.truncate(top_k);
        
        results
    }
}

pub struct MultiModalEncoder {
    semantic_space: Arc<SemanticSpace>,
}

impl MultiModalEncoder {
    pub fn new(config: EncoderConfig) -> Self {
        Self {
            semantic_space: Arc::new(SemanticSpace::new(config)),
        }
    }

    pub fn semantic_space(&self) -> &SemanticSpace {
        &self.semantic_space
    }

    pub async fn encode(&self, input: MultiModalInput) -> Result<Vec<f32>> {
        match input {
            MultiModalInput::Text(text) => self.semantic_space.encode_text(&text).await,
            MultiModalInput::Image { pixels, width, height } => {
                self.semantic_space.encode_image(&pixels, width, height).await
            }
            MultiModalInput::ASVG(asvg) => self.semantic_space.encode_asvg(&asvg).await,
            MultiModalInput::LS3D(scene) => self.semantic_space.encode_ls3d(&scene).await,
        }
    }

    pub async fn encode_batch(&self, inputs: Vec<MultiModalInput>) -> Result<Vec<Vec<f32>>> {
        let mut results = Vec::with_capacity(inputs.len());
        for input in inputs {
            let encoded = self.encode(input).await?;
            results.push(encoded);
        }
        Ok(results)
    }

    pub fn semantic_dim(&self) -> usize {
        self.semantic_space.config.semantic_dim
    }
}

pub enum MultiModalInput {
    Text(String),
    Image {
        pixels: Vec<u8>,
        width: usize,
        height: usize,
    },
    ASVG(ASVGFormat),
    LS3D(LS3DFormat),
}

impl MultiModalInput {
    pub fn text(s: &str) -> Self {
        Self::Text(s.to_string())
    }

    pub fn image(pixels: Vec<u8>, width: usize, height: usize) -> Self {
        Self::Image {
            pixels,
            width,
            height,
        }
    }

    pub fn asvg(format: ASVGFormat) -> Self {
        Self::ASVG(format)
    }

    pub fn ls3d(format: LS3DFormat) -> Self {
        Self::LS3D(format)
    }
}

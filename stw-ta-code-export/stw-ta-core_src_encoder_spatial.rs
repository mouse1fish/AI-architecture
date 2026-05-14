use crate::config::EncoderConfig;
use crate::error::Result;
use crate::formats::{LS3DFormat, LS3DPrimitive, PrimitiveType};
use crate::tensor::Tensor;

pub struct SpatialEncoder {
    config: EncoderConfig,
    primitive_embedding: Tensor,
    position_embedding: Tensor,
    transform_encoder: TransformEncoder,
}

struct TransformEncoder {
    position_weights: Tensor,
    rotation_weights: Tensor,
    scale_weights: Tensor,
}

impl SpatialEncoder {
    pub fn new(config: EncoderConfig) -> Self {
        let semantic_dim = config.semantic_dim;
        
        let primitive_embedding = Tensor::xavier_init(vec![5, semantic_dim]);
        
        let max_primitives = 1000;
        let position_embedding = Tensor::xavier_init(vec![max_primitives, semantic_dim]);
        
        let transform_encoder = TransformEncoder {
            position_weights: Tensor::xavier_init(vec![3, semantic_dim]),
            rotation_weights: Tensor::xavier_init(vec![4, semantic_dim]),
            scale_weights: Tensor::xavier_init(vec![3, semantic_dim]),
        };
        
        Self {
            config,
            primitive_embedding,
            position_embedding,
            transform_encoder,
        }
    }

    pub fn encode_primitive(&self, primitive: &LS3DPrimitive) -> Result<Tensor> {
        let type_idx = match primitive.primitive_type {
            PrimitiveType::Cube => 0,
            PrimitiveType::Sphere => 1,
            PrimitiveType::Cylinder => 2,
            PrimitiveType::Plane => 3,
            PrimitiveType::Cone => 4,
        };
        
        let type_emb = self.get_primitive_embedding(type_idx);
        
        let pos_emb = self.encode_position(&primitive.transform.position)?;
        let rot_emb = self.encode_rotation(&primitive.transform.rotation)?;
        let scale_emb = self.encode_scale(&primitive.transform.scale)?;
        
        let combined = crate::tensor::ops::add(&type_emb, &pos_emb)?;
        let combined = crate::tensor::ops::add(&combined, &rot_emb)?;
        crate::tensor::ops::add(&combined, &scale_emb)
    }

    fn get_primitive_embedding(&self, type_idx: usize) -> Tensor {
        let start = type_idx * self.config.semantic_dim;
        let end = start + self.config.semantic_dim;
        
        let data = self.primitive_embedding.data()[start..end].to_vec();
        Tensor::from_data(vec![self.config.semantic_dim], data, self.primitive_embedding.dtype())
    }

    fn encode_position(&self, position: &[f32; 3]) -> Result<Tensor> {
        let pos_tensor = Tensor::from_data(
            vec![1, 3],
            position.to_vec(),
            crate::config::DataType::Float32,
        );
        
        crate::tensor::ops::matmul(&pos_tensor, &self.transform_encoder.position_weights)
    }

    fn encode_rotation(&self, rotation: &crate::formats::Quaternion) -> Result<Tensor> {
        let rot_tensor = Tensor::from_data(
            vec![1, 4],
            vec![rotation.x, rotation.y, rotation.z, rotation.w],
            crate::config::DataType::Float32,
        );
        
        crate::tensor::ops::matmul(&rot_tensor, &self.transform_encoder.rotation_weights)
    }

    fn encode_scale(&self, scale: &[f32; 3]) -> Result<Tensor> {
        let scale_tensor = Tensor::from_data(
            vec![1, 3],
            scale.to_vec(),
            crate::config::DataType::Float32,
        );
        
        crate::tensor::ops::matmul(&scale_tensor, &self.transform_encoder.scale_weights)
    }

    pub fn encode_scene(&self, scene: &LS3DFormat) -> Result<Tensor> {
        if scene.primitives.is_empty() {
            return Ok(Tensor::zeros(vec![self.config.semantic_dim]));
        }
        
        let mut embeddings = Vec::with_capacity(scene.primitives.len());
        
        for primitive in &scene.primitives {
            let emb = self.encode_primitive(primitive)?;
            embeddings.push(emb);
        }
        
        let concatenated = crate::tensor::ops::concat(
            &embeddings.iter().map(|e| e as &Tensor).collect::<Vec<_>>(),
            0,
        )?;
        
        crate::tensor::ops::mean(&concatenated, Some(0))
    }

    pub fn get_semantic_vector(&self, scene: &LS3DFormat) -> Result<Vec<f32>> {
        let encoded = self.encode_scene(scene)?;
        Ok(encoded.data().to_vec())
    }

    pub fn encode_spatial_relations(&self, scene: &LS3DFormat) -> Result<SpatialRelations> {
        let mut relations = SpatialRelations::default();
        
        let primitives = &scene.primitives;
        for (i, p1) in primitives.iter().enumerate() {
            for (j, p2) in primitives.iter().enumerate() {
                if i < j {
                    let distance = self.compute_distance(
                        &p1.transform.position,
                        &p2.transform.position,
                    );
                    
                    if distance < 10.0 {
                        relations.add_relation(i, j, SpatialRelationType::Near);
                    }
                    
                    if p1.transform.position[1] > p2.transform.position[1] {
                        relations.add_relation(i, j, SpatialRelationType::Above);
                    } else if p1.transform.position[1] < p2.transform.position[1] {
                        relations.add_relation(i, j, SpatialRelationType::Below);
                    }
                    
                    if p1.transform.position[2] > p2.transform.position[2] {
                        relations.add_relation(i, j, SpatialRelationType::Behind);
                    } else if p1.transform.position[2] < p2.transform.position[2] {
                        relations.add_relation(i, j, SpatialRelationType::InFront);
                    }
                }
            }
        }
        
        Ok(relations)
    }

    fn compute_distance(&self, p1: &[f32; 3], p2: &[f32; 3]) -> f32 {
        let dx = p1[0] - p2[0];
        let dy = p1[1] - p2[1];
        let dz = p1[2] - p2[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    }

    pub fn generate_3d_from_text(&self, description: &str) -> Result<LS3DFormat> {
        let mut scene = LS3DFormat::new();
        
        let words: Vec<&str> = description.split_whitespace().collect();
        
        let mut x_offset = 0.0;
        
        for (i, word) in words.iter().enumerate() {
            let primitive_type = self.word_to_primitive(word);
            let color = self.word_to_color(word);
            
            let primitive = LS3DPrimitive {
                id: i as u32,
                label: word.to_string(),
                primitive_type,
                transform: crate::formats::Transform::at_position(x_offset, 0.5, 0.0),
                color,
            };
            
            scene.add_primitive(primitive);
            x_offset += 2.0;
        }
        
        scene.update_bounds();
        
        Ok(scene)
    }

    fn word_to_primitive(&self, word: &str) -> PrimitiveType {
        let word_lower = word.to_lowercase();
        match word_lower.as_str() {
            "cube" | "box" | "block" => PrimitiveType::Cube,
            "sphere" | "ball" | "circle" => PrimitiveType::Sphere,
            "cylinder" | "tube" | "pipe" => PrimitiveType::Cylinder,
            "plane" | "floor" | "ground" => PrimitiveType::Plane,
            "cone" | "pyramid" => PrimitiveType::Cone,
            _ => PrimitiveType::Cube,
        }
    }

    fn word_to_color(&self, word: &str) -> crate::formats::LS3DColor {
        let word_lower = word.to_lowercase();
        match word_lower.as_str() {
            "red" | "crimson" | "scarlet" => crate::formats::LS3DColor::red(),
            "green" | "emerald" | "lime" => crate::formats::LS3DColor::green(),
            "blue" | "azure" | "navy" => crate::formats::LS3DColor::blue(),
            "white" | "light" => crate::formats::LS3DColor::white(),
            "black" | "dark" => crate::formats::LS3DColor::black(),
            _ => crate::formats::LS3DColor::gray(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SpatialRelations {
    pub relations: Vec<(usize, usize, SpatialRelationType)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpatialRelationType {
    Near,
    Far,
    Above,
    Below,
    Left,
    Right,
    InFront,
    Behind,
    Inside,
    Outside,
}

impl SpatialRelations {
    pub fn add_relation(&mut self, a: usize, b: usize, relation: SpatialRelationType) {
        self.relations.push((a, b, relation));
    }
    
    pub fn get_relations_for(&self, index: usize) -> Vec<(usize, SpatialRelationType)> {
        self.relations
            .iter()
            .filter_map(|(a, b, r)| {
                if *a == index {
                    Some((*b, *r))
                } else if *b == index {
                    Some((*a, Self::invert_relation(*r)))
                } else {
                    None
                }
            })
            .collect()
    }
    
    fn invert_relation(r: SpatialRelationType) -> SpatialRelationType {
        match r {
            SpatialRelationType::Above => SpatialRelationType::Below,
            SpatialRelationType::Below => SpatialRelationType::Above,
            SpatialRelationType::Left => SpatialRelationType::Right,
            SpatialRelationType::Right => SpatialRelationType::Left,
            SpatialRelationType::InFront => SpatialRelationType::Behind,
            SpatialRelationType::Behind => SpatialRelationType::InFront,
            SpatialRelationType::Inside => SpatialRelationType::Outside,
            SpatialRelationType::Outside => SpatialRelationType::Inside,
            _ => r,
        }
    }
}

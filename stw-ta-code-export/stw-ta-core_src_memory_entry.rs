use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemoryType {
    Language,
    ASVG,
    LS3D,
    Spatiotemporal,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryMetadata {
    pub id: Uuid,
    pub memory_type: MemoryType,
    pub created_at: DateTime<Utc>,
    pub last_accessed: DateTime<Utc>,
    pub access_count: u64,
    pub session_id: Uuid,
    pub scene_tags: Vec<String>,
    pub source_hash: String,
}

impl MemoryMetadata {
    pub fn new(memory_type: MemoryType, session_id: Uuid) -> Self {
        Self {
            id: Uuid::new_v4(),
            memory_type,
            created_at: Utc::now(),
            last_accessed: Utc::now(),
            access_count: 0,
            session_id,
            scene_tags: Vec::new(),
            source_hash: String::new(),
        }
    }

    pub fn touch(&mut self) {
        self.last_accessed = Utc::now();
        self.access_count += 1;
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryEntry {
    pub metadata: MemoryMetadata,
    pub weight: f32,
    pub semantic_vector: Vec<f32>,
    pub content: MemoryContent,
    pub relations: MemoryRelations,
}

impl MemoryEntry {
    pub fn new(
        memory_type: MemoryType,
        session_id: Uuid,
        content: MemoryContent,
    ) -> Self {
        Self {
            metadata: MemoryMetadata::new(memory_type, session_id),
            weight: 0.0,
            semantic_vector: Vec::new(),
            content,
            relations: MemoryRelations::default(),
        }
    }

    pub fn id(&self) -> Uuid {
        self.metadata.id
    }

    pub fn memory_type(&self) -> MemoryType {
        self.metadata.memory_type
    }

    pub fn touch(&mut self) {
        self.metadata.touch();
    }

    pub fn update_weight(&mut self, delta: f32) {
        self.weight = (self.weight + delta).clamp(-1.0, 1.0);
    }

    pub fn set_semantic_vector(&mut self, vector: Vec<f32>) {
        self.semantic_vector = vector;
    }

    pub fn is_active(&self) -> bool {
        self.weight > -0.3
    }

    pub fn priority(&self) -> f32 {
        if self.weight > 0.6 {
            1.0
        } else if self.weight > 0.0 {
            0.7
        } else if self.weight > -0.3 {
            0.3
        } else {
            0.0
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum MemoryContent {
    Language(LanguageContent),
    ASVG(ASVGContent),
    LS3D(LS3DContent),
    Spatiotemporal(SpatiotemporalContent),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LanguageContent {
    pub text: String,
    pub tokens: Vec<u32>,
    pub intent: Option<String>,
    pub entities: Vec<Entity>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entity {
    pub text: String,
    pub entity_type: String,
    pub start: usize,
    pub end: usize,
}

impl Default for LanguageContent {
    fn default() -> Self {
        Self {
            text: String::new(),
            tokens: Vec::new(),
            intent: None,
            entities: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ASVGContent {
    pub canvas_width: u32,
    pub canvas_height: u32,
    pub global_semantic: String,
    pub elements: Vec<ASVGElement>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ASVGElement {
    pub id: u32,
    pub label: String,
    pub geometry: ASVGGeometry,
    pub color: Color,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ASVGGeometry {
    Line { x1: f32, y1: f32, x2: f32, y2: f32 },
    Rectangle { x: f32, y: f32, width: f32, height: f32 },
    Circle { cx: f32, cy: f32, radius: f32 },
    Polygon { points: Vec<(f32, f32)> },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Color {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Color {
    pub fn new(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b, a: 255 }
    }

    pub fn from_hex(hex: u32) -> Self {
        Self {
            r: ((hex >> 16) & 0xFF) as u8,
            g: ((hex >> 8) & 0xFF) as u8,
            b: (hex & 0xFF) as u8,
            a: 255,
        }
    }

    pub fn to_hex(&self) -> u32 {
        ((self.r as u32) << 16) | ((self.g as u32) << 8) | (self.b as u32)
    }
}

impl Default for Color {
    fn default() -> Self {
        Self::new(128, 128, 128)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LS3DContent {
    pub scene_id: Uuid,
    pub world_bounds: BoundingBox,
    pub primitives: Vec<LS3DPrimitive>,
    pub timeline: Vec<TimelineEvent>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BoundingBox {
    pub min_x: f32,
    pub min_y: f32,
    pub min_z: f32,
    pub max_x: f32,
    pub max_y: f32,
    pub max_z: f32,
}

impl Default for BoundingBox {
    fn default() -> Self {
        Self {
            min_x: -1000.0,
            min_y: -1000.0,
            min_z: -1000.0,
            max_x: 1000.0,
            max_y: 1000.0,
            max_z: 1000.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LS3DPrimitive {
    pub id: u32,
    pub label: String,
    pub primitive_type: PrimitiveType,
    pub transform: Transform,
    pub color: Color,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum PrimitiveType {
    Cube,
    Sphere,
    Cylinder,
    Plane,
    Cone,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Transform {
    pub position: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimelineEvent {
    pub timestamp: DateTime<Utc>,
    pub event_type: String,
    pub description: String,
    pub related_memory_ids: Vec<Uuid>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpatiotemporalContent {
    pub session_start: DateTime<Utc>,
    pub session_end: Option<DateTime<Utc>>,
    pub interactions: Vec<Interaction>,
    pub thought_chain: Vec<Uuid>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Interaction {
    pub timestamp: DateTime<Utc>,
    pub input_type: InputType,
    pub content_summary: String,
    pub related_memory_ids: Vec<Uuid>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum InputType {
    Text,
    Image,
    Command,
    Voice,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemoryRelations {
    pub upstream_ids: Vec<Uuid>,
    pub downstream_ids: Vec<Uuid>,
    pub related_memory_ids: Vec<Uuid>,
    pub related_asvg_id: Option<Uuid>,
    pub related_ls3d_id: Option<Uuid>,
    pub related_language_ids: Vec<Uuid>,
}

impl MemoryRelations {
    pub fn add_upstream(&mut self, id: Uuid) {
        if !self.upstream_ids.contains(&id) {
            self.upstream_ids.push(id);
        }
    }

    pub fn add_downstream(&mut self, id: Uuid) {
        if !self.downstream_ids.contains(&id) {
            self.downstream_ids.push(id);
        }
    }

    pub fn add_related(&mut self, id: Uuid) {
        if !self.related_memory_ids.contains(&id) {
            self.related_memory_ids.push(id);
        }
    }
}

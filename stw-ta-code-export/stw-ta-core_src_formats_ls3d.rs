use crate::error::{Error, Result};
use crate::LS3D_MAGIC;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LS3DFormat {
    pub header: LS3DHeader,
    pub scene: LS3DScene,
    pub metadata: LS3DMetadata,
    pub primitives: Vec<LS3DPrimitive>,
    pub timeline: Vec<TimelineEvent>,
    pub relations: LS3DRelations,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LS3DHeader {
    pub magic: u32,
    pub version: u32,
    pub file_length: u32,
}

impl Default for LS3DHeader {
    fn default() -> Self {
        Self {
            magic: LS3D_MAGIC,
            version: 1,
            file_length: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LS3DScene {
    pub scene_id: Uuid,
    pub world_bounds: BoundingBox,
    pub scene_hierarchy: Vec<SceneNode>,
    pub coordinate_system: CoordinateSystem,
}

impl Default for LS3DScene {
    fn default() -> Self {
        Self {
            scene_id: Uuid::new_v4(),
            world_bounds: BoundingBox::default(),
            scene_hierarchy: Vec::new(),
            coordinate_system: CoordinateSystem::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BoundingBox {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Default for BoundingBox {
    fn default() -> Self {
        Self {
            min: [-1000.0, -1000.0, -1000.0],
            max: [1000.0, 1000.0, 1000.0],
        }
    }
}

impl BoundingBox {
    pub fn new(min: [f32; 3], max: [f32; 3]) -> Self {
        Self { min, max }
    }

    pub fn contains(&self, point: [f32; 3]) -> bool {
        point[0] >= self.min[0]
            && point[0] <= self.max[0]
            && point[1] >= self.min[1]
            && point[1] <= self.max[1]
            && point[2] >= self.min[2]
            && point[2] <= self.max[2]
    }

    pub fn center(&self) -> [f32; 3] {
        [
            (self.min[0] + self.max[0]) / 2.0,
            (self.min[1] + self.max[1]) / 2.0,
            (self.min[2] + self.max[2]) / 2.0,
        ]
    }

    pub fn size(&self) -> [f32; 3] {
        [
            self.max[0] - self.min[0],
            self.max[1] - self.min[1],
            self.max[2] - self.min[2],
        ]
    }

    pub fn expand(&mut self, point: [f32; 3]) {
        for i in 0..3 {
            self.min[i] = self.min[i].min(point[i]);
            self.max[i] = self.max[i].max(point[i]);
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneNode {
    pub id: u32,
    pub name: String,
    pub parent_id: Option<u32>,
    pub primitive_ids: Vec<u32>,
    pub transform: Transform,
}

impl Default for SceneNode {
    fn default() -> Self {
        Self {
            id: 0,
            name: String::new(),
            parent_id: None,
            primitive_ids: Vec::new(),
            transform: Transform::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CoordinateSystem {
    pub up_axis: [f32; 3],
    pub forward_axis: [f32; 3],
    pub right_axis: [f32; 3],
    pub unit_scale: f32,
}

impl Default for CoordinateSystem {
    fn default() -> Self {
        Self {
            up_axis: [0.0, 1.0, 0.0],
            forward_axis: [0.0, 0.0, 1.0],
            right_axis: [1.0, 0.0, 0.0],
            unit_scale: 1.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LS3DMetadata {
    pub id: Uuid,
    pub created_at: DateTime<Utc>,
    pub last_modified: DateTime<Utc>,
    pub main_thought_id: Uuid,
    pub scene_weight: f32,
    pub scene_tags: Vec<String>,
}

impl Default for LS3DMetadata {
    fn default() -> Self {
        Self {
            id: Uuid::new_v4(),
            created_at: Utc::now(),
            last_modified: Utc::now(),
            main_thought_id: Uuid::nil(),
            scene_weight: 0.0,
            scene_tags: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LS3DPrimitive {
    pub id: u32,
    pub label: String,
    pub primitive_type: PrimitiveType,
    pub transform: Transform,
    pub color: LS3DColor,
}

impl Default for LS3DPrimitive {
    fn default() -> Self {
        Self {
            id: 0,
            label: String::new(),
            primitive_type: PrimitiveType::Cube,
            transform: Transform::default(),
            color: LS3DColor::gray(),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum PrimitiveType {
    Cube,
    Sphere,
    Cylinder,
    Plane,
    Cone,
}

impl PrimitiveType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Cube => "cube",
            Self::Sphere => "sphere",
            Self::Cylinder => "cylinder",
            Self::Plane => "plane",
            Self::Cone => "cone",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "cube" => Some(Self::Cube),
            "sphere" => Some(Self::Sphere),
            "cylinder" => Some(Self::Cylinder),
            "plane" => Some(Self::Plane),
            "cone" => Some(Self::Cone),
            _ => None,
        }
    }

    pub fn default_dimensions(&self) -> [f32; 3] {
        match self {
            Self::Cube => [1.0, 1.0, 1.0],
            Self::Sphere => [0.5, 0.5, 0.5],
            Self::Cylinder => [0.5, 1.0, 0.5],
            Self::Plane => [1.0, 0.01, 1.0],
            Self::Cone => [0.5, 1.0, 0.5],
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Transform {
    pub position: [f32; 3],
    pub rotation: Quaternion,
    pub scale: [f32; 3],
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            rotation: Quaternion::identity(),
            scale: [1.0, 1.0, 1.0],
        }
    }
}

impl Transform {
    pub fn at_position(x: f32, y: f32, z: f32) -> Self {
        Self {
            position: [x, y, z],
            ..Default::default()
        }
    }

    pub fn with_scale(mut self, sx: f32, sy: f32, sz: f32) -> Self {
        self.scale = [sx, sy, sz];
        self
    }

    pub fn with_rotation(mut self, q: Quaternion) -> Self {
        self.rotation = q;
        self
    }

    pub fn translate(&mut self, dx: f32, dy: f32, dz: f32) {
        self.position[0] += dx;
        self.position[1] += dy;
        self.position[2] += dz;
    }

    pub fn rotate(&mut self, q: Quaternion) {
        self.rotation = q * self.rotation;
    }

    pub fn scale_by(&mut self, sx: f32, sy: f32, sz: f32) {
        self.scale[0] *= sx;
        self.scale[1] *= sy;
        self.scale[2] *= sz;
    }

    pub fn to_matrix(&self) -> [[f32; 4]; 4] {
        let q = self.rotation;
        let (x, y, z) = (self.position[0], self.position[1], self.position[2]);
        let (sx, sy, sz) = (self.scale[0], self.scale[1], self.scale[2]);

        let (qx, qy, qz, qw) = (q.x, q.y, q.z, q.w);
        let xx = qx * qx;
        let yy = qy * qy;
        let zz = qz * qz;
        let xy = qx * qy;
        let xz = qx * qz;
        let yz = qy * qz;
        let wx = qw * qx;
        let wy = qw * qy;
        let wz = qw * qz;

        [
            [(1.0 - 2.0 * (yy + zz)) * sx, (2.0 * (xy + wz)) * sx, (2.0 * (xz - wy)) * sx, 0.0],
            [(2.0 * (xy - wz)) * sy, (1.0 - 2.0 * (xx + zz)) * sy, (2.0 * (yz + wx)) * sy, 0.0],
            [(2.0 * (xz + wy)) * sz, (2.0 * (yz - wx)) * sz, (1.0 - 2.0 * (xx + yy)) * sz, 0.0],
            [x, y, z, 1.0],
        ]
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Quaternion {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Default for Quaternion {
    fn default() -> Self {
        Self::identity()
    }
}

impl Quaternion {
    pub fn identity() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            w: 1.0,
        }
    }

    pub fn from_axis_angle(axis: [f32; 3], angle: f32) -> Self {
        let half_angle = angle / 2.0;
        let s = half_angle.sin();
        let c = half_angle.cos();
        
        let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        if len == 0.0 {
            return Self::identity();
        }
        
        Self {
            x: axis[0] / len * s,
            y: axis[1] / len * s,
            z: axis[2] / len * s,
            w: c,
        }
    }

    pub fn from_euler(pitch: f32, yaw: f32, roll: f32) -> Self {
        let (sp, cp) = (pitch / 2.0).sin_cos();
        let (sy, cy) = (yaw / 2.0).sin_cos();
        let (sr, cr) = (roll / 2.0).sin_cos();

        Self {
            x: sr * cp * cy - cr * sp * sy,
            y: cr * sp * cy + sr * cp * sy,
            z: cr * cp * sy - sr * sp * cy,
            w: cr * cp * cy + sr * sp * sy,
        }
    }

    pub fn normalize(&self) -> Self {
        let len = (self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w).sqrt();
        if len == 0.0 {
            return Self::identity();
        }
        Self {
            x: self.x / len,
            y: self.y / len,
            z: self.z / len,
            w: self.w / len,
        }
    }
}

impl std::ops::Mul for Quaternion {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        Self {
            x: self.w * other.x + self.x * other.w + self.y * other.z - self.z * other.y,
            y: self.w * other.y - self.x * other.z + self.y * other.w + self.z * other.x,
            z: self.w * other.z + self.x * other.y - self.y * other.x + self.z * other.w,
            w: self.w * other.w - self.x * other.x - self.y * other.y - self.z * other.z,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LS3DColor {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl LS3DColor {
    pub fn new(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b, a: 255 }
    }

    pub fn gray() -> Self {
        Self::new(128, 128, 128)
    }

    pub fn white() -> Self {
        Self::new(255, 255, 255)
    }

    pub fn black() -> Self {
        Self::new(0, 0, 0)
    }

    pub fn red() -> Self {
        Self::new(255, 0, 0)
    }

    pub fn green() -> Self {
        Self::new(0, 255, 0)
    }

    pub fn blue() -> Self {
        Self::new(0, 0, 255)
    }

    pub fn from_hex(hex: u32) -> Self {
        Self {
            r: ((hex >> 16) & 0xFF) as u8,
            g: ((hex >> 8) & 0xFF) as u8,
            b: (hex & 0xFF) as u8,
            a: 255,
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

impl TimelineEvent {
    pub fn new(event_type: &str, description: &str) -> Self {
        Self {
            timestamp: Utc::now(),
            event_type: event_type.to_string(),
            description: description.to_string(),
            related_memory_ids: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LS3DRelations {
    pub asvg_id: Option<Uuid>,
    pub language_thought_ids: Vec<Uuid>,
    pub memory_id: Option<Uuid>,
    pub weight: f32,
}

impl LS3DFormat {
    pub fn new() -> Self {
        Self {
            header: LS3DHeader::default(),
            scene: LS3DScene::default(),
            metadata: LS3DMetadata::default(),
            primitives: Vec::new(),
            timeline: Vec::new(),
            relations: LS3DRelations::default(),
        }
    }

    pub fn add_primitive(&mut self, primitive: LS3DPrimitive) -> u32 {
        let id = self.primitives.len() as u32;
        let mut primitive = primitive;
        primitive.id = id;
        self.primitives.push(primitive);
        id
    }

    pub fn get_primitive(&self, id: u32) -> Option<&LS3DPrimitive> {
        self.primitives.get(id as usize)
    }

    pub fn get_primitive_mut(&mut self, id: u32) -> Option<&mut LS3DPrimitive> {
        self.primitives.get_mut(id as usize)
    }

    pub fn remove_primitive(&mut self, id: u32) -> Option<LS3DPrimitive> {
        if (id as usize) < self.primitives.len() {
            Some(self.primitives.remove(id as usize))
        } else {
            None
        }
    }

    pub fn add_scene_node(&mut self, node: SceneNode) -> u32 {
        let id = self.scene.scene_hierarchy.len() as u32;
        let mut node = node;
        node.id = id;
        self.scene.scene_hierarchy.push(node);
        id
    }

    pub fn add_timeline_event(&mut self, event: TimelineEvent) {
        self.timeline.push(event);
    }

    pub fn update_bounds(&mut self) {
        let mut bounds = BoundingBox::default();
        
        for primitive in &self.primitives {
            let pos = primitive.transform.position;
            let scale = primitive.transform.scale;
            
            let dims = primitive.primitive_type.default_dimensions();
            let half_size = [
                dims[0] * scale[0] / 2.0,
                dims[1] * scale[1] / 2.0,
                dims[2] * scale[2] / 2.0,
            ];
            
            bounds.expand([
                pos[0] - half_size[0],
                pos[1] - half_size[1],
                pos[2] - half_size[2],
            ]);
            bounds.expand([
                pos[0] + half_size[0],
                pos[1] + half_size[1],
                pos[2] + half_size[2],
            ]);
        }
        
        self.scene.world_bounds = bounds;
    }

    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string_pretty(self).map_err(|e| Error::Format(format!("JSON serialization failed: {}", e)))
    }

    pub fn from_json(json: &str) -> Result<Self> {
        serde_json::from_str(json).map_err(|e| Error::Format(format!("JSON deserialization failed: {}", e)))
    }
}

pub struct LS3DWriter;

impl LS3DWriter {
    pub fn write(format: &LS3DFormat, writer: &mut impl Write) -> Result<()> {
        let data = bincode::serialize(format)?;
        
        let header = LS3DHeader {
            magic: LS3D_MAGIC,
            version: 1,
            file_length: data.len() as u32,
        };
        
        let header_bytes = bincode::serialize(&header)?;
        writer.write_all(&header_bytes)?;
        writer.write_all(&data)?;
        
        Ok(())
    }

    pub fn write_to_bytes(format: &LS3DFormat) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        Self::write(format, &mut bytes)?;
        Ok(bytes)
    }
}

pub struct LS3DReader;

impl LS3DReader {
    pub fn read(reader: &mut impl Read) -> Result<LS3DFormat> {
        let header: LS3DHeader = bincode::deserialize_from(reader)?;
        
        if header.magic != LS3D_MAGIC {
            return Err(Error::Format("Invalid LS3D magic number".into()));
        }
        
        let format: LS3DFormat = bincode::deserialize_from(reader)?;
        Ok(format)
    }

    pub fn read_from_bytes(bytes: &[u8]) -> Result<LS3DFormat> {
        let header: LS3DHeader = bincode::deserialize(&bytes[..24])?;
        
        if header.magic != LS3D_MAGIC {
            return Err(Error::Format("Invalid LS3D magic number".into()));
        }
        
        let format: LS3DFormat = bincode::deserialize(&bytes[24..])?;
        Ok(format)
    }
}

impl Default for LS3DFormat {
    fn default() -> Self {
        Self::new()
    }
}

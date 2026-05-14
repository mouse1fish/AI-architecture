use crate::error::{Error, Result};
use crate::ASVG_MAGIC;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ASVGFormat {
    pub header: ASVGHeader,
    pub metadata: ASVGMetadata,
    pub global_semantic: String,
    pub elements: Vec<ASVGElement>,
    pub relations: ASVGRelations,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ASVGHeader {
    pub magic: u32,
    pub version: u32,
    pub file_length: u32,
}

impl Default for ASVGHeader {
    fn default() -> Self {
        Self {
            magic: ASVG_MAGIC,
            version: 1,
            file_length: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ASVGMetadata {
    pub id: Uuid,
    pub created_at: DateTime<Utc>,
    pub source_hash: String,
    pub scene_tags: Vec<String>,
    pub thought_id: Uuid,
    pub weight: f32,
}

impl Default for ASVGMetadata {
    fn default() -> Self {
        Self {
            id: Uuid::new_v4(),
            created_at: Utc::now(),
            source_hash: String::new(),
            scene_tags: Vec::new(),
            thought_id: Uuid::nil(),
            weight: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ASVGElement {
    pub id: u32,
    pub label: String,
    pub geometry: ASVGGeometry,
    pub color: ASVGColor,
    pub stroke_width: f32,
}

impl Default for ASVGElement {
    fn default() -> Self {
        Self {
            id: 0,
            label: String::new(),
            geometry: ASVGGeometry::Rectangle {
                x: 0.0,
                y: 0.0,
                width: 100.0,
                height: 100.0,
            },
            color: ASVGColor::gray(),
            stroke_width: 2.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum ASVGGeometry {
    Line {
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
    },
    Rectangle {
        x: f32,
        y: f32,
        width: f32,
        height: f32,
    },
    Circle {
        cx: f32,
        cy: f32,
        radius: f32,
    },
    Polygon {
        points: [(f32, f32); 8],
        point_count: u8,
    },
}

impl ASVGGeometry {
    pub fn line(x1: f32, y1: f32, x2: f32, y2: f32) -> Self {
        Self::Line { x1, y1, x2, y2 }
    }

    pub fn rectangle(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self::Rectangle {
            x,
            y,
            width,
            height,
        }
    }

    pub fn circle(cx: f32, cy: f32, radius: f32) -> Self {
        Self::Circle { cx, cy, radius }
    }

    pub fn polygon(points: &[(f32, f32)]) -> Self {
        let mut pts = [(0.0f32, 0.0f32); 8];
        let count = points.len().min(8);
        for i in 0..count {
            pts[i] = points[i];
        }
        Self::Polygon {
            points: pts,
            point_count: count as u8,
        }
    }

    pub fn get_points(&self) -> Vec<(f32, f32)> {
        match self {
            Self::Line { x1, y1, x2, y2 } => vec![(*x1, *y1), (*x2, *y2)],
            Self::Rectangle { x, y, width, height } => vec![
                (*x, *y),
                (x + width, *y),
                (x + width, y + height),
                (*x, y + height),
            ],
            Self::Circle { cx, cy, radius } => {
                let mut points = Vec::new();
                for i in 0..32 {
                    let angle = i as f32 * std::f32::consts::TAU / 32.0;
                    points.push((
                        cx + radius * angle.cos(),
                        cy + radius * angle.sin(),
                    ));
                }
                points
            }
            Self::Polygon { points, point_count } => {
                points[..*point_count as usize].to_vec()
            }
        }
    }

    pub fn bounding_box(&self) -> (f32, f32, f32, f32) {
        let points = self.get_points();
        let min_x = points.iter().map(|p| p.0).fold(f32::INFINITY, f32::min);
        let min_y = points.iter().map(|p| p.1).fold(f32::INFINITY, f32::min);
        let max_x = points.iter().map(|p| p.0).fold(f32::NEG_INFINITY, f32::max);
        let max_y = points.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max);
        (min_x, min_y, max_x - min_x, max_y - min_y)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ASVGColor {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl ASVGColor {
    pub fn new(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b, a: 255 }
    }

    pub fn with_alpha(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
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

    pub fn to_hex(&self) -> u32 {
        ((self.r as u32) << 16) | ((self.g as u32) << 8) | (self.b as u32)
    }

    pub fn to_rgba(&self) -> u32 {
        ((self.r as u32) << 24)
            | ((self.g as u32) << 16)
            | ((self.b as u32) << 8)
            | (self.a as u32)
    }

    pub fn to_css(&self) -> String {
        if self.a == 255 {
            format!("#{:02x}{:02x}{:02x}", self.r, self.g, self.b)
        } else {
            format!(
                "rgba({}, {}, {}, {})",
                self.r,
                self.g,
                self.b,
                self.a as f32 / 255.0
            )
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ASVGRelations {
    pub ls3d_id: Option<Uuid>,
    pub memory_id: Option<Uuid>,
    pub conversation_id: Option<Uuid>,
    pub upstream_thought_ids: Vec<Uuid>,
    pub downstream_thought_ids: Vec<Uuid>,
}

impl ASVGFormat {
    pub fn new() -> Self {
        Self {
            header: ASVGHeader::default(),
            metadata: ASVGMetadata::default(),
            global_semantic: String::new(),
            elements: Vec::new(),
            relations: ASVGRelations::default(),
        }
    }

    pub fn with_semantic(mut self, semantic: &str) -> Self {
        self.global_semantic = semantic.to_string();
        self
    }

    pub fn add_element(&mut self, element: ASVGElement) -> u32 {
        let id = self.elements.len() as u32;
        let mut element = element;
        element.id = id;
        self.elements.push(element);
        id
    }

    pub fn get_element(&self, id: u32) -> Option<&ASVGElement> {
        self.elements.get(id as usize)
    }

    pub fn get_element_mut(&mut self, id: u32) -> Option<&mut ASVGElement> {
        self.elements.get_mut(id as usize)
    }

    pub fn remove_element(&mut self, id: u32) -> Option<ASVGElement> {
        if (id as usize) < self.elements.len() {
            Some(self.elements.remove(id as usize))
        } else {
            None
        }
    }

    pub fn bounding_box(&self) -> (f32, f32, f32, f32) {
        if self.elements.is_empty() {
            return (0.0, 0.0, 100.0, 100.0);
        }

        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;

        for element in &self.elements {
            let (x, y, w, h) = element.geometry.bounding_box();
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x + w);
            max_y = max_y.max(y + h);
        }

        (min_x, min_y, max_x - min_x, max_y - min_y)
    }

    pub fn to_svg(&self) -> String {
        let (x, y, w, h) = self.bounding_box();
        let padding = 10.0;
        
        let mut svg = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="{} {} {} {}">"#,
            x - padding,
            y - padding,
            w + padding * 2.0,
            h + padding * 2.0
        );

        svg.push_str(&format!(
            r#"<!-- Global Semantic: {} -->"#,
            self.global_semantic
        ));

        for element in &self.elements {
            let element_svg = self.element_to_svg(element);
            svg.push_str(&element_svg);
        }

        svg.push_str("</svg>");
        svg
    }

    fn element_to_svg(&self, element: &ASVGElement) -> String {
        let fill = element.color.to_css();
        let stroke = "black";
        let stroke_width = element.stroke_width;

        let shape = match &element.geometry {
            ASVGGeometry::Line { x1, y1, x2, y2 } => {
                format!(
                    r#"<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="{}" stroke-width="{}"/>"#,
                    x1, y1, x2, y2, fill, stroke_width
                )
            }
            ASVGGeometry::Rectangle { x, y, width, height } => {
                format!(
                    r#"<rect x="{}" y="{}" width="{}" height="{}" fill="{}" stroke="{}" stroke-width="{}"/>"#,
                    x, y, width, height, fill, stroke, stroke_width
                )
            }
            ASVGGeometry::Circle { cx, cy, radius } => {
                format!(
                    r#"<circle cx="{}" cy="{}" r="{}" fill="{}" stroke="{}" stroke-width="{}"/>"#,
                    cx, cy, radius, fill, stroke, stroke_width
                )
            }
            ASVGGeometry::Polygon { points, point_count } => {
                let pts: Vec<String> = points[..*point_count as usize]
                    .iter()
                    .map(|(x, y)| format!("{},{}", x, y))
                    .collect();
                format!(
                    r#"<polygon points="{}" fill="{}" stroke="{}" stroke-width="{}"/>"#,
                    pts.join(" "), fill, stroke, stroke_width
                )
            }
        };

        format!(
            r#"<!-- {} -->{}"#,
            element.label, shape
        )
    }
}

pub struct ASVGWriter;

impl ASVGWriter {
    pub fn write(format: &ASVGFormat, writer: &mut impl Write) -> Result<()> {
        let data = bincode::serialize(format)?;
        
        let header = ASVGHeader {
            magic: ASVG_MAGIC,
            version: 1,
            file_length: data.len() as u32,
        };
        
        let header_bytes = bincode::serialize(&header)?;
        writer.write_all(&header_bytes)?;
        writer.write_all(&data)?;
        
        Ok(())
    }

    pub fn write_to_bytes(format: &ASVGFormat) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        Self::write(format, &mut bytes)?;
        Ok(bytes)
    }
}

pub struct ASVGReader;

impl ASVGReader {
    pub fn read(reader: &mut impl Read) -> Result<ASVGFormat> {
        let header: ASVGHeader = bincode::deserialize_from(reader)?;
        
        if header.magic != ASVG_MAGIC {
            return Err(Error::Format("Invalid ASVG magic number".into()));
        }
        
        let format: ASVGFormat = bincode::deserialize_from(reader)?;
        Ok(format)
    }

    pub fn read_from_bytes(bytes: &[u8]) -> Result<ASVGFormat> {
        let header: ASVGHeader = bincode::deserialize(&bytes[..24])?;
        
        if header.magic != ASVG_MAGIC {
            return Err(Error::Format("Invalid ASVG magic number".into()));
        }
        
        let format: ASVGFormat = bincode::deserialize(&bytes[24..])?;
        Ok(format)
    }
}

impl Default for ASVGFormat {
    fn default() -> Self {
        Self::new()
    }
}

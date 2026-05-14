use crate::config::{Config, EncoderConfig, MemoryConfig, SchedulerConfig};
use crate::encoder::{MultiModalEncoder, MultiModalInput, SemanticSpace};
use crate::error::Result;
use crate::formats::{ASVGFormat, LS3DFormat};
use crate::memory::{MemoryStore, MemoryStats};
use crate::scheduler::{ParallelScheduler, Task, TaskResult, TaskType};
use crate::thought::{ThoughtRegistry, ThoughtType, ThoughtUnit, WeightSystem};
use std::sync::Arc;
use tokio::sync::RwLock;
use uuid::Uuid;

pub struct MainThought {
    id: Uuid,
    config: Config,
    memory_store: Arc<MemoryStore>,
    thought_registry: Arc<ThoughtRegistry>,
    encoder: Arc<MultiModalEncoder>,
    scheduler: Arc<ParallelScheduler>,
    weight_system: Arc<WeightSystem>,
    current_session: Arc<RwLock<Uuid>>,
}

impl MainThought {
    pub fn new(config: Config) -> Self {
        let memory_store = Arc::new(MemoryStore::new(config.memory.clone()));
        let thought_registry = Arc::new(ThoughtRegistry::new());
        let encoder = Arc::new(MultiModalEncoder::new(config.encoder.clone()));
        let scheduler = Arc::new(ParallelScheduler::new(config.scheduler.clone()));
        let weight_system = Arc::new(WeightSystem::new(config.memory.clone()));
        let current_session = Arc::new(RwLock::new(Uuid::new_v4()));
        
        Self {
            id: Uuid::new_v4(),
            config,
            memory_store,
            thought_registry,
            encoder,
            scheduler,
            weight_system,
            current_session,
        }
    }

    pub async fn initialize(&self) -> Result<()> {
        self.memory_store.initialize().await?;
        Ok(())
    }

    pub async fn process_input(&self, input: UserInput) -> Result<ProcessingResult> {
        let session_id = *self.current_session.read().await;
        
        let thought = self.create_thought_from_input(&input, session_id).await?;
        let thought_id = thought.id();
        
        self.thought_registry.register(thought).await?;
        
        let semantic_vector = self.encode_input(&input).await?;
        
        self.thought_registry
            .update(thought_id, |t| {
                t.set_semantic_vector(semantic_vector.clone());
            })
            .await?;
        
        let relevant_memories = self.retrieve_relevant_memories(&semantic_vector).await?;
        
        let response = self.generate_response(&input, &relevant_memories).await?;
        
        self.store_interaction(&input, &response, thought_id).await?;
        
        Ok(ProcessingResult {
            response,
            thought_id,
            relevant_memories: relevant_memories.iter().map(|m| m.id()).collect(),
        })
    }

    async fn create_thought_from_input(&self, input: &UserInput, session_id: Uuid) -> Result<ThoughtUnit> {
        let thought = match input {
            UserInput::Text(text) => ThoughtUnit::language(text, session_id),
            UserInput::Image { pixels, width, height } => {
                let asvg = self.encoder.semantic_space()
                    .image_encoder.read().await
                    .extract_asvg(pixels, *width, *height)?;
                ThoughtUnit::asvg(asvg, session_id)
            }
            UserInput::Command(cmd) => ThoughtUnit::language(cmd, session_id),
        };
        
        Ok(thought)
    }

    async fn encode_input(&self, input: &UserInput) -> Result<Vec<f32>> {
        let mm_input = match input {
            UserInput::Text(text) => MultiModalInput::text(text),
            UserInput::Image { pixels, width, height } => {
                MultiModalInput::image(pixels.clone(), *width, *height)
            }
            UserInput::Command(cmd) => MultiModalInput::text(cmd),
        };
        
        self.encoder.encode(mm_input).await
    }

    async fn retrieve_relevant_memories(&self, query: &[f32]) -> Result<Vec<crate::memory::MemoryEntry>> {
        let results = self.memory_store.search_by_semantic(query, 10).await;
        
        let mut memories = Vec::new();
        for result in results {
            if let Some(memory) = self.memory_store.retrieve(result.entry_id).await? {
                memories.push(memory);
            }
        }
        
        Ok(memories)
    }

    async fn generate_response(&self, input: &UserInput, memories: &[crate::memory::MemoryEntry]) -> Result<String> {
        match input {
            UserInput::Text(text) => {
                let context = self.build_context(memories);
                Ok(format!("Response to: {}\nContext: {}", text, context))
            }
            UserInput::Image { .. } => {
                Ok("Image processed and stored in memory.".to_string())
            }
            UserInput::Command(cmd) => {
                self.execute_command(cmd).await
            }
        }
    }

    fn build_context(&self, memories: &[crate::memory::MemoryEntry]) -> String {
        memories
            .iter()
            .filter_map(|m| match &m.content {
                crate::memory::entry::MemoryContent::Language(lang) => Some(lang.text.clone()),
                _ => None,
            })
            .take(3)
            .collect::<Vec<_>>()
            .join(" | ")
    }

    async fn execute_command(&self, cmd: &str) -> Result<String> {
        let parts: Vec<&str> = cmd.split_whitespace().collect();
        
        if parts.is_empty() {
            return Ok("Empty command".to_string());
        }
        
        match parts[0] {
            "/stats" => {
                let stats = self.memory_store.get_stats().await;
                Ok(format!(
                    "Memory Stats: {} total entries, {} language, {} ASVG, {} LS3D",
                    stats.total_entries,
                    stats.language_count,
                    stats.asvg_count,
                    stats.ls3d_count
                ))
            }
            "/search" => {
                if parts.len() > 1 {
                    let query = parts[1..].join(" ");
                    let vector = self.encoder.encode(MultiModalInput::text(&query)).await?;
                    let results = self.memory_store.search_by_semantic(&vector, 5).await;
                    Ok(format!("Found {} results", results.len()))
                } else {
                    Ok("Usage: /search <query>".to_string())
                }
            }
            "/clear" => {
                self.thought_registry.clear().await;
                Ok("Thought registry cleared".to_string())
            }
            "/new_session" => {
                let mut session = self.current_session.write().await;
                *session = Uuid::new_v4();
                Ok("New session started".to_string())
            }
            _ => Ok(format!("Unknown command: {}", cmd)),
        }
    }

    async fn store_interaction(&self, input: &UserInput, response: &str, thought_id: Uuid) -> Result<()> {
        let session_id = *self.current_session.read().await;
        
        let mut spatiotemporal = ThoughtUnit::spatiotemporal(session_id);
        if let Some(content) = spatiotemporal.get_spatiotemporal_content_mut() {
            content.summary = format!("Input: {:?}, Response: {}", input, response);
        }
        
        self.thought_registry.register(spatiotemporal).await?;
        
        Ok(())
    }

    pub async fn process_image_to_3d(&self, pixels: &[u8], width: usize, height: usize) -> Result<LS3DFormat> {
        let session_id = *self.current_session.read().await;
        
        let asvg = self.encoder.semantic_space()
            .image_encoder.read().await
            .extract_asvg(pixels, width, height)?;
        
        let scene = self.asvg_to_ls3d(&asvg)?;
        
        let thought = ThoughtUnit::ls3d(scene.clone(), session_id);
        self.thought_registry.register(thought).await?;
        
        Ok(scene)
    }

    fn asvg_to_ls3d(&self, asvg: &ASVGFormat) -> Result<LS3DFormat> {
        let mut scene = LS3DFormat::new();
        
        for element in &asvg.elements {
            let primitive = self.element_to_primitive(element);
            scene.add_primitive(primitive);
        }
        
        scene.update_bounds();
        Ok(scene)
    }

    fn element_to_primitive(&self, element: &crate::formats::ASVGElement) -> crate::formats::LS3DPrimitive {
        use crate::formats::{LS3DColor, LS3DPrimitive, PrimitiveType, Transform};
        
        let (x, y, z) = match &element.geometry {
            crate::formats::ASVGGeometry::Rectangle { x, y, width, height } => {
                (*x + width / 2.0, 0.0, *y + height / 2.0)
            }
            crate::formats::ASVGGeometry::Circle { cx, cy, radius } => {
                (*cx, 0.0, *cy)
            }
            crate::formats::ASVGGeometry::Line { x1, y1, x2, y2 } => {
                ((*x1 + x2) / 2.0, 0.0, (*y1 + y2) / 2.0)
            }
            crate::formats::ASVGGeometry::Polygon { points, point_count } => {
                let sum_x: f32 = points[..*point_count as usize].iter().map(|p| p.0).sum();
                let sum_y: f32 = points[..*point_count as usize].iter().map(|p| p.1).sum();
                (sum_x / *point_count as f32, 0.0, sum_y / *point_count as f32)
            }
        };
        
        LS3DPrimitive {
            id: element.id,
            label: element.label.clone(),
            primitive_type: PrimitiveType::Cube,
            transform: Transform::at_position(x / 100.0, 0.5, z / 100.0),
            color: LS3DColor::new(element.color.r, element.color.g, element.color.b),
        }
    }

    pub async fn generate_3d_from_text(&self, description: &str) -> Result<LS3DFormat> {
        let session_id = *self.current_session.read().await;
        
        let scene = self.encoder.semantic_space()
            .spatial_encoder.read().await
            .generate_3d_from_text(description)?;
        
        let thought = ThoughtUnit::ls3d(scene.clone(), session_id);
        self.thought_registry.register(thought).await?;
        
        Ok(scene)
    }

    pub async fn get_stats(&self) -> SystemStats {
        let memory_stats = self.memory_store.get_stats().await;
        let thought_stats = self.thought_registry.get_stats().await;
        let scheduler_status = self.scheduler.status().await;
        
        SystemStats {
            memory: memory_stats,
            thoughts: thought_stats,
            scheduler: scheduler_status,
        }
    }

    pub fn id(&self) -> Uuid {
        self.id
    }

    pub async fn shutdown(&self) -> Result<()> {
        self.scheduler.shutdown().await;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub enum UserInput {
    Text(String),
    Image {
        pixels: Vec<u8>,
        width: usize,
        height: usize,
    },
    Command(String),
}

impl UserInput {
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

    pub fn command(cmd: &str) -> Self {
        Self::Command(cmd.to_string())
    }
}

#[derive(Debug, Clone)]
pub struct ProcessingResult {
    pub response: String,
    pub thought_id: Uuid,
    pub relevant_memories: Vec<Uuid>,
}

#[derive(Debug, Clone)]
pub struct SystemStats {
    pub memory: MemoryStats,
    pub thoughts: crate::thought::registry::ThoughtRegistryStats,
    pub scheduler: crate::scheduler::SchedulerStatus,
}

impl Default for MainThought {
    fn default() -> Self {
        Self::new(Config::default())
    }
}

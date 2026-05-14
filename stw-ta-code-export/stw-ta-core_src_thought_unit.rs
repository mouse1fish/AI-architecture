use crate::formats::{ASVGFormat, LS3DFormat};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ThoughtType {
    Language,
    ASVG,
    LS3D,
    Spatiotemporal,
}

impl ThoughtType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Language => "language",
            Self::ASVG => "asvg",
            Self::LS3D => "ls3d",
            Self::Spatiotemporal => "spatiotemporal",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "language" => Some(Self::Language),
            "asvg" => Some(Self::ASVG),
            "ls3d" => Some(Self::LS3D),
            "spatiotemporal" => Some(Self::Spatiotemporal),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ThoughtState {
    Idle,
    Running,
    Blocked,
    Disabled,
}

impl ThoughtState {
    pub fn is_active(&self) -> bool {
        matches!(self, Self::Idle | Self::Running)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThoughtMetadata {
    pub id: Uuid,
    pub thought_type: ThoughtType,
    pub created_at: DateTime<Utc>,
    pub last_accessed: DateTime<Utc>,
    pub access_count: u64,
    pub session_id: Uuid,
    pub scene_tags: Vec<String>,
    pub source_hash: String,
}

impl ThoughtMetadata {
    pub fn new(thought_type: ThoughtType, session_id: Uuid) -> Self {
        Self {
            id: Uuid::new_v4(),
            thought_type,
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
pub enum ThoughtContent {
    Language(LanguageThought),
    ASVG(ASVGThought),
    LS3D(LS3DThought),
    Spatiotemporal(SpatiotemporalThought),
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LanguageThought {
    pub text: String,
    pub tokens: Vec<u32>,
    pub intent: Option<String>,
    pub entities: Vec<Entity>,
    pub reasoning_chain: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entity {
    pub text: String,
    pub entity_type: String,
    pub start: usize,
    pub end: usize,
    pub confidence: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ASVGThought {
    pub format: ASVGFormat,
    pub source_image_hash: Option<String>,
    pub extraction_confidence: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LS3DThought {
    pub format: LS3DFormat,
    pub source_type: LS3DSourceType,
    pub conversion_confidence: f32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum LS3DSourceType {
    ASVG,
    Text,
    DirectInput,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpatiotemporalThought {
    pub session_start: DateTime<Utc>,
    pub session_end: Option<DateTime<Utc>>,
    pub interactions: Vec<Interaction>,
    pub thought_chain: Vec<Uuid>,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Interaction {
    pub timestamp: DateTime<Utc>,
    pub input_type: InputType,
    pub content_summary: String,
    pub related_thought_ids: Vec<Uuid>,
    pub user_feedback: Option<Feedback>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum InputType {
    Text,
    Image,
    Command,
    Voice,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum Feedback {
    Positive,
    Negative,
    Neutral,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThoughtRelations {
    pub upstream_ids: Vec<Uuid>,
    pub downstream_ids: Vec<Uuid>,
    pub related_memory_ids: Vec<Uuid>,
    pub related_asvg_id: Option<Uuid>,
    pub related_ls3d_id: Option<Uuid>,
    pub related_language_ids: Vec<Uuid>,
}

impl Default for ThoughtRelations {
    fn default() -> Self {
        Self {
            upstream_ids: Vec::new(),
            downstream_ids: Vec::new(),
            related_memory_ids: Vec::new(),
            related_asvg_id: None,
            related_ls3d_id: None,
            related_language_ids: Vec::new(),
        }
    }
}

impl ThoughtRelations {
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

    pub fn add_related_memory(&mut self, id: Uuid) {
        if !self.related_memory_ids.contains(&id) {
            self.related_memory_ids.push(id);
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThoughtUnit {
    pub metadata: ThoughtMetadata,
    pub weight: f32,
    pub semantic_vector: Vec<f32>,
    pub content: ThoughtContent,
    pub relations: ThoughtRelations,
    pub state: ThoughtState,
}

impl ThoughtUnit {
    pub fn new(thought_type: ThoughtType, session_id: Uuid, content: ThoughtContent) -> Self {
        Self {
            metadata: ThoughtMetadata::new(thought_type, session_id),
            weight: 0.0,
            semantic_vector: Vec::new(),
            content,
            relations: ThoughtRelations::default(),
            state: ThoughtState::Idle,
        }
    }

    pub fn language(text: &str, session_id: Uuid) -> Self {
        let content = ThoughtContent::Language(LanguageThought {
            text: text.to_string(),
            tokens: Vec::new(),
            intent: None,
            entities: Vec::new(),
            reasoning_chain: Vec::new(),
        });
        Self::new(ThoughtType::Language, session_id, content)
    }

    pub fn asvg(format: ASVGFormat, session_id: Uuid) -> Self {
        let content = ThoughtContent::ASVG(ASVGThought {
            format,
            source_image_hash: None,
            extraction_confidence: 1.0,
        });
        Self::new(ThoughtType::ASVG, session_id, content)
    }

    pub fn ls3d(format: LS3DFormat, session_id: Uuid) -> Self {
        let content = ThoughtContent::LS3D(LS3DThought {
            format,
            source_type: LS3DSourceType::DirectInput,
            conversion_confidence: 1.0,
        });
        Self::new(ThoughtType::LS3D, session_id, content)
    }

    pub fn spatiotemporal(session_id: Uuid) -> Self {
        let content = ThoughtContent::Spatiotemporal(SpatiotemporalThought {
            session_start: Utc::now(),
            session_end: None,
            interactions: Vec::new(),
            thought_chain: Vec::new(),
            summary: String::new(),
        });
        Self::new(ThoughtType::Spatiotemporal, session_id, content)
    }

    pub fn id(&self) -> Uuid {
        self.metadata.id
    }

    pub fn thought_type(&self) -> ThoughtType {
        self.metadata.thought_type
    }

    pub fn touch(&mut self) {
        self.metadata.touch();
    }

    pub fn update_weight(&mut self, delta: f32) {
        self.weight = (self.weight + delta).clamp(-1.0, 1.0);
        self.update_state();
    }

    pub fn set_weight(&mut self, weight: f32) {
        self.weight = weight.clamp(-1.0, 1.0);
        self.update_state();
    }

    fn update_state(&mut self) {
        if self.weight < -0.3 {
            self.state = ThoughtState::Disabled;
        } else if self.state == ThoughtState::Disabled && self.weight >= -0.3 {
            self.state = ThoughtState::Idle;
        }
    }

    pub fn set_semantic_vector(&mut self, vector: Vec<f32>) {
        self.semantic_vector = vector;
    }

    pub fn is_active(&self) -> bool {
        self.state.is_active() && self.weight > -0.3
    }

    pub fn is_disabled(&self) -> bool {
        self.state == ThoughtState::Disabled || self.weight <= -0.3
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

    pub fn set_running(&mut self) {
        if self.state == ThoughtState::Idle {
            self.state = ThoughtState::Running;
        }
    }

    pub fn set_idle(&mut self) {
        if self.state == ThoughtState::Running {
            self.state = ThoughtState::Idle;
        }
    }

    pub fn set_blocked(&mut self) {
        self.state = ThoughtState::Blocked;
    }

    pub fn add_scene_tag(&mut self, tag: &str) {
        if !self.metadata.scene_tags.contains(&tag.to_string()) {
            self.metadata.scene_tags.push(tag.to_string());
        }
    }

    pub fn get_language_content(&self) -> Option<&LanguageThought> {
        match &self.content {
            ThoughtContent::Language(content) => Some(content),
            _ => None,
        }
    }

    pub fn get_language_content_mut(&mut self) -> Option<&mut LanguageThought> {
        match &mut self.content {
            ThoughtContent::Language(content) => Some(content),
            _ => None,
        }
    }

    pub fn get_asvg_content(&self) -> Option<&ASVGThought> {
        match &self.content {
            ThoughtContent::ASVG(content) => Some(content),
            _ => None,
        }
    }

    pub fn get_asvg_content_mut(&mut self) -> Option<&mut ASVGThought> {
        match &mut self.content {
            ThoughtContent::ASVG(content) => Some(content),
            _ => None,
        }
    }

    pub fn get_ls3d_content(&self) -> Option<&LS3DThought> {
        match &self.content {
            ThoughtContent::LS3D(content) => Some(content),
            _ => None,
        }
    }

    pub fn get_ls3d_content_mut(&mut self) -> Option<&mut LS3DThought> {
        match &mut self.content {
            ThoughtContent::LS3D(content) => Some(content),
            _ => None,
        }
    }

    pub fn get_spatiotemporal_content(&self) -> Option<&SpatiotemporalThought> {
        match &self.content {
            ThoughtContent::Spatiotemporal(content) => Some(content),
            _ => None,
        }
    }

    pub fn get_spatiotemporal_content_mut(&mut self) -> Option<&mut SpatiotemporalThought> {
        match &mut self.content {
            ThoughtContent::Spatiotemporal(content) => Some(content),
            _ => None,
        }
    }
}

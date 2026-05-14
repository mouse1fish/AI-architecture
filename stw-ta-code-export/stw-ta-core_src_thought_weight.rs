use crate::config::MemoryConfig;
use crate::error::Result;
use crate::thought::{ThoughtState, ThoughtUnit};
use chrono::Utc;

pub struct WeightSystem {
    config: MemoryConfig,
}

impl WeightSystem {
    pub fn new(config: MemoryConfig) -> Self {
        Self { config }
    }

    pub fn compute_weight_update(
        &self,
        thought: &ThoughtUnit,
        usage_count: u32,
        relevance: f32,
        feedback: Option<f32>,
    ) -> f32 {
        let positive_gain = self.compute_positive_gain(usage_count, relevance);
        let decay = self.compute_decay(thought);
        let feedback_correction = feedback.unwrap_or(0.0);
        
        positive_gain - decay + feedback_correction
    }

    fn compute_positive_gain(&self, usage_count: u32, relevance: f32) -> f32 {
        let usage_factor = (usage_count as f32).ln().max(0.0) / 10.0;
        let relevance_factor = relevance.max(0.0);
        
        0.01 * usage_factor * relevance_factor
    }

    fn compute_decay(&self, thought: &ThoughtUnit) -> f32 {
        let days_since_access = (Utc::now() - thought.metadata.last_accessed)
            .num_days()
            .max(0) as f32;
        
        self.config.time_decay_lambda * days_since_access * 0.001
    }

    pub fn apply_feedback(&self, current_weight: f32, positive: bool) -> f32 {
        let delta = if positive { 0.1 } else { -0.2 };
        (current_weight + delta).clamp(-1.0, 1.0)
    }

    pub fn get_weight_tier(weight: f32) -> WeightTier {
        if weight > 0.6 {
            WeightTier::High
        } else if weight > 0.0 {
            WeightTier::Normal
        } else if weight > -0.3 {
            WeightTier::Low
        } else {
            WeightTier::Disabled
        }
    }

    pub fn should_promote(&self, thought: &ThoughtUnit) -> bool {
        let tier = Self::get_weight_tier(thought.weight);
        match tier {
            WeightTier::Disabled => thought.weight > -0.3,
            WeightTier::Low => thought.weight > 0.0,
            WeightTier::Normal => thought.weight > 0.6,
            WeightTier::High => false,
        }
    }

    pub fn should_demote(&self, thought: &ThoughtUnit) -> bool {
        let tier = Self::get_weight_tier(thought.weight);
        let days_since_access = (Utc::now() - thought.metadata.last_accessed)
            .num_days()
            .max(0) as u32;
        
        match tier {
            WeightTier::High => days_since_access > 1 || thought.weight < 0.6,
            WeightTier::Normal => days_since_access > 7 || thought.weight < 0.0,
            WeightTier::Low => days_since_access > 30 || thought.weight < -0.3,
            WeightTier::Disabled => false,
        }
    }

    pub fn compute_retrieval_priority(&self, thought: &ThoughtUnit) -> f32 {
        if thought.is_disabled() {
            return 0.0;
        }
        
        let weight_score = (thought.weight + 1.0) / 2.0;
        let time_score = self.compute_time_score(thought);
        let access_score = (thought.metadata.access_count as f32).ln().max(0.0) / 10.0;
        
        0.5 * weight_score + 0.3 * time_score + 0.2 * access_score
    }

    fn compute_time_score(&self, thought: &ThoughtUnit) -> f32 {
        let days = (Utc::now() - thought.metadata.last_accessed)
            .num_days()
            .max(0) as f32;
        (-self.config.time_decay_lambda * days).exp()
    }

    pub fn update_thought_weight(&self, thought: &mut ThoughtUnit, delta: f32) {
        thought.update_weight(delta);
    }

    pub fn apply_positive_feedback(&self, thought: &mut ThoughtUnit) {
        let new_weight = self.apply_feedback(thought.weight, true);
        thought.set_weight(new_weight);
    }

    pub fn apply_negative_feedback(&self, thought: &mut ThoughtUnit) {
        let new_weight = self.apply_feedback(thought.weight, false);
        thought.set_weight(new_weight);
    }

    pub fn decay_all(&self, thoughts: &mut [ThoughtUnit]) {
        for thought in thoughts.iter_mut() {
            if thought.is_active() {
                let decay = self.compute_decay(thought);
                thought.update_weight(-decay);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightTier {
    High,
    Normal,
    Low,
    Disabled,
}

impl WeightTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::High => "high",
            Self::Normal => "normal",
            Self::Low => "low",
            Self::Disabled => "disabled",
        }
    }

    pub fn priority(&self) -> f32 {
        match self {
            Self::High => 1.0,
            Self::Normal => 0.7,
            Self::Low => 0.3,
            Self::Disabled => 0.0,
        }
    }
}

impl Default for WeightSystem {
    fn default() -> Self {
        Self::new(MemoryConfig::default())
    }
}

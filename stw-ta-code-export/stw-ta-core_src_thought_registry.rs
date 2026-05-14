use crate::error::{Error, Result};
use crate::thought::{ThoughtType, ThoughtUnit};
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::RwLock;
use uuid::Uuid;

pub struct ThoughtRegistry {
    units: Arc<RwLock<HashMap<Uuid, ThoughtUnit>>>,
    by_type: Arc<RwLock<HashMap<ThoughtType, Vec<Uuid>>>>,
    by_session: Arc<RwLock<HashMap<Uuid, Vec<Uuid>>>>,
}

impl ThoughtRegistry {
    pub fn new() -> Self {
        Self {
            units: Arc::new(RwLock::new(HashMap::new())),
            by_type: Arc::new(RwLock::new(HashMap::new())),
            by_session: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    pub async fn register(&self, unit: ThoughtUnit) -> Result<Uuid> {
        let id = unit.id();
        let thought_type = unit.thought_type();
        let session_id = unit.metadata.session_id;
        
        {
            let mut units = self.units.write().await;
            units.insert(id, unit);
        }
        
        {
            let mut by_type = self.by_type.write().await;
            by_type.entry(thought_type).or_insert_with(Vec::new).push(id);
        }
        
        {
            let mut by_session = self.by_session.write().await;
            by_session.entry(session_id).or_insert_with(Vec::new).push(id);
        }
        
        Ok(id)
    }

    pub async fn unregister(&self, id: Uuid) -> Result<ThoughtUnit> {
        let unit = {
            let mut units = self.units.write().await;
            units.remove(&id).ok_or_else(|| Error::ThoughtNotFound(id.to_string()))?
        };
        
        {
            let mut by_type = self.by_type.write().await;
            if let Some(ids) = by_type.get_mut(&unit.thought_type()) {
                ids.retain(|&x| x != id);
            }
        }
        
        {
            let mut by_session = self.by_session.write().await;
            if let Some(ids) = by_session.get_mut(&unit.metadata.session_id) {
                ids.retain(|&x| x != id);
            }
        }
        
        Ok(unit)
    }

    pub async fn get(&self, id: Uuid) -> Option<ThoughtUnit> {
        let units = self.units.read().await;
        units.get(&id).cloned()
    }

    pub async fn get_mut(&self, id: Uuid) -> Option<ThoughtUnit> {
        let units = self.units.read().await;
        units.get(&id).cloned()
    }

    pub async fn update(&self, id: Uuid, updater: impl FnOnce(&mut ThoughtUnit)) -> Result<()> {
        let mut units = self.units.write().await;
        if let Some(unit) = units.get_mut(&id) {
            updater(unit);
            Ok(())
        } else {
            Err(Error::ThoughtNotFound(id.to_string()))
        }
    }

    pub async fn contains(&self, id: Uuid) -> bool {
        let units = self.units.read().await;
        units.contains_key(&id)
    }

    pub async fn len(&self) -> usize {
        let units = self.units.read().await;
        units.len()
    }

    pub async fn is_empty(&self) -> bool {
        self.len().await == 0
    }

    pub async fn get_by_type(&self, thought_type: ThoughtType) -> Vec<ThoughtUnit> {
        let by_type = self.by_type.read().await;
        let units = self.units.read().await;
        
        by_type
            .get(&thought_type)
            .map(|ids| {
                ids.iter()
                    .filter_map(|id| units.get(id).cloned())
                    .collect()
            })
            .unwrap_or_default()
    }

    pub async fn get_by_session(&self, session_id: Uuid) -> Vec<ThoughtUnit> {
        let by_session = self.by_session.read().await;
        let units = self.units.read().await;
        
        by_session
            .get(&session_id)
            .map(|ids| {
                ids.iter()
                    .filter_map(|id| units.get(id).cloned())
                    .collect()
            })
            .unwrap_or_default()
    }

    pub async fn get_active(&self) -> Vec<ThoughtUnit> {
        let units = self.units.read().await;
        units.values().filter(|u| u.is_active()).cloned().collect()
    }

    pub async fn get_by_weight_range(&self, min: f32, max: f32) -> Vec<ThoughtUnit> {
        let units = self.units.read().await;
        units
            .values()
            .filter(|u| u.weight >= min && u.weight <= max)
            .cloned()
            .collect()
    }

    pub async fn get_high_priority(&self) -> Vec<ThoughtUnit> {
        self.get_by_weight_range(0.6, 1.0).await
    }

    pub async fn get_disabled(&self) -> Vec<ThoughtUnit> {
        self.get_by_weight_range(-1.0, -0.3).await
    }

    pub async fn search_by_semantic(
        &self,
        query_vector: &[f32],
        top_k: usize,
    ) -> Vec<(ThoughtUnit, f32)> {
        let units = self.units.read().await;
        
        let mut results: Vec<(ThoughtUnit, f32)> = units
            .values()
            .filter(|u| u.is_active() && !u.semantic_vector.is_empty())
            .filter_map(|u| {
                let similarity = cosine_similarity(query_vector, &u.semantic_vector);
                if similarity > 0.0 {
                    Some((u.clone(), similarity))
                } else {
                    None
                }
            })
            .collect();
        
        results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        results.truncate(top_k);
        
        results
    }

    pub async fn get_all_ids(&self) -> Vec<Uuid> {
        let units = self.units.read().await;
        units.keys().copied().collect()
    }

    pub async fn clear(&self) {
        let mut units = self.units.write().await;
        let mut by_type = self.by_type.write().await;
        let mut by_session = self.by_session.write().await;
        
        units.clear();
        by_type.clear();
        by_session.clear();
    }

    pub async fn get_stats(&self) -> ThoughtRegistryStats {
        let units = self.units.read().await;
        
        let mut stats = ThoughtRegistryStats::default();
        stats.total_count = units.len();
        
        for unit in units.values() {
            match unit.thought_type() {
                ThoughtType::Language => stats.language_count += 1,
                ThoughtType::ASVG => stats.asvg_count += 1,
                ThoughtType::LS3D => stats.ls3d_count += 1,
                ThoughtType::Spatiotemporal => stats.spatiotemporal_count += 1,
            }
            
            if unit.weight > 0.6 {
                stats.high_priority_count += 1;
            } else if unit.weight > 0.0 {
                stats.normal_priority_count += 1;
            } else if unit.weight > -0.3 {
                stats.low_priority_count += 1;
            } else {
                stats.disabled_count += 1;
            }
        }
        
        stats
    }
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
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

impl Default for ThoughtRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, Default)]
pub struct ThoughtRegistryStats {
    pub total_count: usize,
    pub language_count: usize,
    pub asvg_count: usize,
    pub ls3d_count: usize,
    pub spatiotemporal_count: usize,
    pub high_priority_count: usize,
    pub normal_priority_count: usize,
    pub low_priority_count: usize,
    pub disabled_count: usize,
}

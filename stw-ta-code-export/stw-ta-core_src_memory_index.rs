use crate::config::MemoryConfig;
use crate::error::{Error, Result};
use crate::memory::entry::MemoryEntry;
use crate::tensor::Tensor;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub entry_id: Uuid,
    pub score: f32,
    pub time_score: f32,
    pub semantic_score: f32,
    pub weight_score: f32,
    pub scene_score: f32,
}

impl SearchResult {
    pub fn new(
        entry_id: Uuid,
        time_score: f32,
        semantic_score: f32,
        weight_score: f32,
        scene_score: f32,
        config: &MemoryConfig,
    ) -> Self {
        let score = time_score * config.retrieval_alpha
            + semantic_score * config.retrieval_beta
            + weight_score * config.retrieval_gamma
            + scene_score * config.retrieval_delta;
        
        Self {
            entry_id,
            score,
            time_score,
            semantic_score,
            weight_score,
            scene_score,
        }
    }
}

pub struct MemoryIndex {
    entries: HashMap<Uuid, MemoryEntry>,
    semantic_index: Vec<(Uuid, Vec<f32>)>,
    scene_index: HashMap<String, Vec<Uuid>>,
    time_index: Vec<(Uuid, DateTime<Utc>)>,
    config: MemoryConfig,
}

impl MemoryIndex {
    pub fn new(config: MemoryConfig) -> Self {
        Self {
            entries: HashMap::new(),
            semantic_index: Vec::new(),
            scene_index: HashMap::new(),
            time_index: Vec::new(),
            config,
        }
    }

    pub fn insert(&mut self, entry: MemoryEntry) {
        let id = entry.id();
        
        for tag in &entry.metadata.scene_tags {
            self.scene_index
                .entry(tag.clone())
                .or_insert_with(Vec::new)
                .push(id);
        }
        
        if !entry.semantic_vector.is_empty() {
            self.semantic_index.push((id, entry.semantic_vector.clone()));
        }
        
        self.time_index.push((id, entry.metadata.created_at));
        
        self.entries.insert(id, entry);
    }

    pub fn remove(&mut self, id: Uuid) -> Option<MemoryEntry> {
        let entry = self.entries.remove(&id)?;
        
        for tag in &entry.metadata.scene_tags {
            if let Some(ids) = self.scene_index.get_mut(tag) {
                ids.retain(|&x| x != id);
            }
        }
        
        self.semantic_index.retain(|(x, _)| *x != id);
        self.time_index.retain(|(x, _)| *x != id);
        
        Some(entry)
    }

    pub fn get(&self, id: Uuid) -> Option<&MemoryEntry> {
        self.entries.get(&id)
    }

    pub fn get_mut(&mut self, id: Uuid) -> Option<&mut MemoryEntry> {
        self.entries.get_mut(&id)
    }

    pub fn contains(&self, id: Uuid) -> bool {
        self.entries.contains_key(&id)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn search(
        &self,
        query_vector: Option<&[f32]>,
        scene_tags: Option<&[String]>,
        time_range: Option<(DateTime<Utc>, DateTime<Utc>)>,
        top_k: usize,
    ) -> Vec<SearchResult> {
        let mut results: Vec<SearchResult> = self
            .entries
            .values()
            .filter(|entry| entry.is_active())
            .map(|entry| {
                let time_score = self.compute_time_score(entry);
                let semantic_score = self.compute_semantic_score(entry, query_vector);
                let weight_score = self.compute_weight_score(entry);
                let scene_score = self.compute_scene_score(entry, scene_tags);
                
                SearchResult::new(
                    entry.id(),
                    time_score,
                    semantic_score,
                    weight_score,
                    scene_score,
                    &self.config,
                )
            })
            .collect();
        
        if let Some((start, end)) = time_range {
            results.retain(|r| {
                if let Some(entry) = self.entries.get(&r.entry_id) {
                    entry.metadata.created_at >= start && entry.metadata.created_at <= end
                } else {
                    false
                }
            });
        }
        
        results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        results.truncate(top_k);
        
        results
    }

    fn compute_time_score(&self, entry: &MemoryEntry) -> f32 {
        let days = (Utc::now() - entry.metadata.last_accessed)
            .num_days()
            .max(0) as f32;
        (-self.config.time_decay_lambda * days).exp()
    }

    fn compute_semantic_score(&self, entry: &MemoryEntry, query_vector: Option<&[f32]>) -> f32 {
        match query_vector {
            Some(query) if !entry.semantic_vector.is_empty() => {
                cosine_similarity(query, &entry.semantic_vector)
            }
            _ => 0.5,
        }
    }

    fn compute_weight_score(&self, entry: &MemoryEntry) -> f32 {
        (entry.weight + 1.0) / 2.0
    }

    fn compute_scene_score(&self, entry: &MemoryEntry, scene_tags: Option<&[String]>) -> f32 {
        match scene_tags {
            Some(tags) if !tags.is_empty() => {
                let matching = entry
                    .metadata
                    .scene_tags
                    .iter()
                    .filter(|t| tags.contains(t))
                    .count();
                matching as f32 / tags.len().max(1) as f32
            }
            _ => 0.5,
        }
    }

    pub fn search_by_semantic(&self, query_vector: &[f32], top_k: usize) -> Vec<SearchResult> {
        let mut results: Vec<(Uuid, f32)> = self
            .semantic_index
            .iter()
            .filter_map(|(id, vec)| {
                if let Some(entry) = self.entries.get(id) {
                    if entry.is_active() {
                        let sim = cosine_similarity(query_vector, vec);
                        return Some((*id, sim));
                    }
                }
                None
            })
            .collect();
        
        results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        results.truncate(top_k);
        
        results
            .into_iter()
            .map(|(id, sim)| {
                let entry = self.entries.get(&id).unwrap();
                let time_score = self.compute_time_score(entry);
                let weight_score = self.compute_weight_score(entry);
                
                SearchResult::new(
                    id,
                    time_score,
                    sim,
                    weight_score,
                    0.5,
                    &self.config,
                )
            })
            .collect()
    }

    pub fn search_by_time(
        &self,
        start: DateTime<Utc>,
        end: DateTime<Utc>,
        top_k: usize,
    ) -> Vec<SearchResult> {
        let mut results: Vec<SearchResult> = self
            .time_index
            .iter()
            .filter(|(_, time)| *time >= start && *time <= end)
            .filter_map(|(id, _)| {
                if let Some(entry) = self.entries.get(id) {
                    if entry.is_active() {
                        let time_score = self.compute_time_score(entry);
                        let weight_score = self.compute_weight_score(entry);
                        
                        return Some(SearchResult::new(
                            *id,
                            time_score,
                            0.5,
                            weight_score,
                            0.5,
                            &self.config,
                        ));
                    }
                }
                None
            })
            .collect();
        
        results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        results.truncate(top_k);
        
        results
    }

    pub fn search_by_scene(&self, tags: &[String], top_k: usize) -> Vec<SearchResult> {
        let mut matching_ids: Vec<Uuid> = Vec::new();
        
        for tag in tags {
            if let Some(ids) = self.scene_index.get(tag) {
                for id in ids {
                    if !matching_ids.contains(id) {
                        matching_ids.push(*id);
                    }
                }
            }
        }
        
        let mut results: Vec<SearchResult> = matching_ids
            .into_iter()
            .filter_map(|id| {
                if let Some(entry) = self.entries.get(&id) {
                    if entry.is_active() {
                        let time_score = self.compute_time_score(entry);
                        let weight_score = self.compute_weight_score(entry);
                        let scene_score = self.compute_scene_score(entry, Some(tags));
                        
                        return Some(SearchResult::new(
                            id,
                            time_score,
                            0.5,
                            weight_score,
                            scene_score,
                            &self.config,
                        ));
                    }
                }
                None
            })
            .collect();
        
        results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        results.truncate(top_k);
        
        results
    }

    pub fn update_semantic_vector(&mut self, id: Uuid, vector: Vec<f32>) -> Result<()> {
        if let Some(entry) = self.entries.get_mut(&id) {
            entry.semantic_vector = vector.clone();
            
            if let Some(pos) = self.semantic_index.iter().position(|(x, _)| *x == id) {
                self.semantic_index[pos].1 = vector;
            } else {
                self.semantic_index.push((id, vector));
            }
            
            Ok(())
        } else {
            Err(Error::MemoryNotFound(id.to_string()))
        }
    }

    pub fn get_all_ids(&self) -> Vec<Uuid> {
        self.entries.keys().copied().collect()
    }

    pub fn get_entries_by_type(&self, memory_type: crate::memory::entry::MemoryType) -> Vec<&MemoryEntry> {
        self.entries
            .values()
            .filter(|e| e.memory_type() == memory_type)
            .collect()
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

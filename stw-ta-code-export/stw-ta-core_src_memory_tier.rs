use crate::config::MemoryConfig;
use crate::error::{Error, Result};
use crate::memory::entry::{MemoryEntry, MemoryType};
use chrono::{DateTime, Utc};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::RwLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryTier {
    Hot,
    Warm,
    Cold,
    Archive,
}

impl MemoryTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Hot => "hot",
            Self::Warm => "warm",
            Self::Cold => "cold",
            Self::Archive => "archive",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "hot" => Some(Self::Hot),
            "warm" => Some(Self::Warm),
            "cold" => Some(Self::Cold),
            "archive" => Some(Self::Archive),
            _ => None,
        }
    }
}

pub struct TierManager {
    config: MemoryConfig,
    hot_cache: Arc<RwLock<lru::LruCache<uuid::Uuid, MemoryEntry>>>,
    current_hot_size: Arc<RwLock<usize>>,
}

impl TierManager {
    pub fn new(config: MemoryConfig) -> Self {
        let hot_capacity = config.hot_memory_max_mb * 1024 * 1024 / 1024;
        Self {
            config,
            hot_cache: Arc::new(RwLock::new(lru::LruCache::new(
                std::num::NonZeroUsize::new(hot_capacity.max(100)).unwrap(),
            ))),
            current_hot_size: Arc::new(RwLock::new(0)),
        }
    }

    pub async fn determine_tier(&self, entry: &MemoryEntry) -> MemoryTier {
        let days_since_access = (Utc::now() - entry.metadata.last_accessed)
            .num_days()
            .max(0) as u32;

        if entry.weight >= self.config.hot_weight_threshold {
            return MemoryTier::Hot;
        }

        if entry.weight >= self.config.warm_weight_threshold
            && days_since_access < self.config.cold_days_threshold
        {
            return MemoryTier::Warm;
        }

        if days_since_access < self.config.archive_days_threshold {
            return MemoryTier::Cold;
        }

        MemoryTier::Archive
    }

    pub async fn should_promote(&self, entry: &MemoryEntry, current_tier: MemoryTier) -> bool {
        match current_tier {
            MemoryTier::Archive => entry.weight > self.config.warm_weight_threshold,
            MemoryTier::Cold => {
                entry.weight > self.config.hot_weight_threshold
                    || entry.metadata.access_count > 5
            }
            MemoryTier::Warm => entry.weight > self.config.hot_weight_threshold,
            MemoryTier::Hot => false,
        }
    }

    pub async fn should_demote(&self, entry: &MemoryEntry, current_tier: MemoryTier) -> bool {
        let days_since_access = (Utc::now() - entry.metadata.last_accessed)
            .num_days()
            .max(0) as u32;

        match current_tier {
            MemoryTier::Hot => {
                entry.weight < self.config.hot_weight_threshold
                    || days_since_access > 1
            }
            MemoryTier::Warm => {
                entry.weight < self.config.warm_weight_threshold
                    || days_since_access > self.config.cold_days_threshold
            }
            MemoryTier::Cold => days_since_access > self.config.archive_days_threshold,
            MemoryTier::Archive => false,
        }
    }

    pub async fn get_hot(&self, id: uuid::Uuid) -> Option<MemoryEntry> {
        let mut cache = self.hot_cache.write().await;
        cache.get(&id).cloned()
    }

    pub async fn put_hot(&self, entry: MemoryEntry) -> Option<MemoryEntry> {
        let mut cache = self.hot_cache.write().await;
        let id = entry.id();
        cache.put(id, entry)
    }

    pub async fn remove_hot(&self, id: uuid::Uuid) -> Option<MemoryEntry> {
        let mut cache = self.hot_cache.write().await;
        cache.pop(&id)
    }

    pub async fn clear_hot(&self) {
        let mut cache = self.hot_cache.write().await;
        cache.clear();
    }

    pub fn get_tier_path(&self, tier: MemoryTier) -> PathBuf {
        match tier {
            MemoryTier::Hot => PathBuf::from("memory://hot"),
            MemoryTier::Warm => self.config.warm_memory_path.clone(),
            MemoryTier::Cold => self.config.cold_memory_path.clone(),
            MemoryTier::Archive => self.config.archive_memory_path.clone(),
        }
    }

    pub fn get_entry_path(&self, tier: MemoryTier, id: uuid::Uuid) -> PathBuf {
        let base = self.get_tier_path(tier);
        base.join(format!("{}.mem", id))
    }
}

mod lru {
    use std::collections::HashMap;
    use std::hash::Hash;

    pub struct LruCache<K, V> {
        capacity: usize,
        cache: HashMap<K, V>,
        order: Vec<K>,
    }

    impl<K: Clone + Eq + Hash, V: Clone> LruCache<K, V> {
        pub fn new(capacity: std::num::NonZeroUsize) -> Self {
            Self {
                capacity: capacity.get(),
                cache: HashMap::new(),
                order: Vec::new(),
            }
        }

        pub fn get(&mut self, key: &K) -> Option<&V> {
            if self.cache.contains_key(key) {
                self.order.retain(|k| k != key);
                self.order.push(key.clone());
            }
            self.cache.get(key)
        }

        pub fn put(&mut self, key: K, value: V) -> Option<V> {
            let old = self.cache.insert(key.clone(), value);
            if old.is_none() && self.cache.len() > self.capacity {
                if let Some(old_key) = self.order.first().cloned() {
                    self.cache.remove(&old_key);
                    self.order.remove(0);
                }
            }
            self.order.retain(|k| k != &key);
            self.order.push(key);
            old
        }

        pub fn pop(&mut self, key: &K) -> Option<V> {
            self.order.retain(|k| k != key);
            self.cache.remove(key)
        }

        pub fn clear(&mut self) {
            self.cache.clear();
            self.order.clear();
        }
    }
}

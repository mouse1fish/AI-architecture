use crate::config::MemoryConfig;
use crate::crypto::{decrypt_data, encrypt_data};
use crate::error::{Error, Result};
use crate::memory::entry::{MemoryContent, MemoryEntry, MemoryType};
use crate::memory::index::{MemoryIndex, SearchResult};
use crate::memory::tier::{MemoryTier, TierManager};
use chrono::Utc;
use lz4::{Decoder, Encoder};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::RwLock;
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MemoryFileHeader {
    magic: u32,
    version: u32,
    flags: u32,
    compressed: bool,
    encrypted: bool,
    checksum: u32,
}

const MEMORY_FILE_MAGIC: u32 = 0x4D454D52;
const MEMORY_FILE_VERSION: u32 = 1;

pub struct MemoryStore {
    config: MemoryConfig,
    index: Arc<RwLock<MemoryIndex>>,
    tier_manager: Arc<TierManager>,
    encryption_key: Option<[u8; 32]>,
}

impl MemoryStore {
    pub fn new(config: MemoryConfig) -> Self {
        let tier_manager = Arc::new(TierManager::new(config.clone()));
        let index = Arc::new(RwLock::new(MemoryIndex::new(config.clone())));
        
        Self {
            config,
            index,
            tier_manager,
            encryption_key: None,
        }
    }

    pub fn with_encryption(mut self, key: [u8; 32]) -> Self {
        self.encryption_key = Some(key);
        self
    }

    pub async fn initialize(&self) -> Result<()> {
        fs::create_dir_all(&self.config.warm_memory_path)?;
        fs::create_dir_all(&self.config.cold_memory_path)?;
        fs::create_dir_all(&self.config.archive_memory_path)?;
        
        self.load_all_memories().await?;
        
        Ok(())
    }

    async fn load_all_memories(&self) -> Result<()> {
        self.load_memories_from_dir(&self.config.warm_memory_path).await?;
        self.load_memories_from_dir(&self.config.cold_memory_path).await?;
        self.load_memories_from_dir(&self.config.archive_memory_path).await?;
        Ok(())
    }

    async fn load_memories_from_dir(&self, dir: &PathBuf) -> Result<()> {
        if !dir.exists() {
            return Ok(());
        }
        
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            
            if path.extension().map_or(false, |ext| ext == "mem") {
                if let Ok(memory_entry) = self.load_memory_file(&path).await {
                    let mut index = self.index.write().await;
                    index.insert(memory_entry);
                }
            }
        }
        
        Ok(())
    }

    async fn load_memory_file(&self, path: &PathBuf) -> Result<MemoryEntry> {
        let mut file = File::open(path)?;
        let mut header_bytes = [0u8; 24];
        file.read_exact(&mut header_bytes)?;
        
        let header: MemoryFileHeader = bincode::deserialize(&header_bytes)?;
        
        if header.magic != MEMORY_FILE_MAGIC {
            return Err(Error::Format("Invalid memory file magic".into()));
        }
        
        let mut data = Vec::new();
        file.read_to_end(&mut data)?;
        
        if header.encrypted {
            if let Some(key) = &self.encryption_key {
                data = decrypt_data(&data, key)?;
            }
        }
        
        if header.compressed {
            let mut decoder = Decoder::new(&data[..])?;
            let mut decompressed = Vec::new();
            decoder.read_to_end(&mut decompressed)?;
            data = decompressed;
        }
        
        let entry: MemoryEntry = bincode::deserialize(&data)?;
        Ok(entry)
    }

    pub async fn store(&self, entry: MemoryEntry) -> Result<Uuid> {
        let id = entry.id();
        
        {
            let mut index = self.index.write().await;
            index.insert(entry.clone());
        }
        
        let tier = self.tier_manager.determine_tier(&entry).await;
        self.persist_memory(&entry, tier).await?;
        
        if tier == MemoryTier::Hot {
            self.tier_manager.put_hot(entry).await;
        }
        
        Ok(id)
    }

    async fn persist_memory(&self, entry: &MemoryEntry, tier: MemoryTier) -> Result<()> {
        if tier == MemoryTier::Hot {
            return Ok(());
        }
        
        let path = self.tier_manager.get_entry_path(tier, entry.id());
        
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        
        let mut data = bincode::serialize(entry)?;
        
        let compressed = self.config.compression_level > 0;
        if compressed {
            let mut encoder = Encoder::new(Vec::new(), self.config.compression_level as u32)?;
            encoder.write_all(&data)?;
            let (compressed_data, _) = encoder.finish()?;
            data = compressed_data;
        }
        
        let encrypted = self.encryption_key.is_some();
        if let Some(key) = &self.encryption_key {
            data = encrypt_data(&data, key)?;
        }
        
        let checksum = blake3::hash(&data).as_bytes()[0..4].try_into()
            .map(|arr: [u8; 4]| u32::from_le_bytes(arr))
            .unwrap_or(0);
        
        let header = MemoryFileHeader {
            magic: MEMORY_FILE_MAGIC,
            version: MEMORY_FILE_VERSION,
            flags: 0,
            compressed,
            encrypted,
            checksum,
        };
        
        let header_bytes = bincode::serialize(&header)?;
        
        let mut file = File::create(&path)?;
        file.write_all(&header_bytes)?;
        file.write_all(&data)?;
        
        Ok(())
    }

    pub async fn retrieve(&self, id: Uuid) -> Result<Option<MemoryEntry>> {
        if let Some(entry) = self.tier_manager.get_hot(id).await {
            return Ok(Some(entry));
        }
        
        let index = self.index.read().await;
        if let Some(entry) = index.get(id) {
            let mut entry = entry.clone();
            entry.touch();
            drop(index);
            
            let mut index = self.index.write().await;
            if let Some(stored) = index.get_mut(id) {
                stored.metadata.touch();
            }
            
            return Ok(Some(entry));
        }
        
        Ok(None)
    }

    pub async fn search(
        &self,
        query_vector: Option<&[f32]>,
        scene_tags: Option<&[String]>,
        time_range: Option<(chrono::DateTime<Utc>, chrono::DateTime<Utc>)>,
        top_k: usize,
    ) -> Vec<SearchResult> {
        let index = self.index.read().await;
        index.search(query_vector, scene_tags, time_range, top_k)
    }

    pub async fn search_by_semantic(&self, query_vector: &[f32], top_k: usize) -> Vec<SearchResult> {
        let index = self.index.read().await;
        index.search_by_semantic(query_vector, top_k)
    }

    pub async fn search_by_time(
        &self,
        start: chrono::DateTime<Utc>,
        end: chrono::DateTime<Utc>,
        top_k: usize,
    ) -> Vec<SearchResult> {
        let index = self.index.read().await;
        index.search_by_time(start, end, top_k)
    }

    pub async fn search_by_scene(&self, tags: &[String], top_k: usize) -> Vec<SearchResult> {
        let index = self.index.read().await;
        index.search_by_scene(tags, top_k)
    }

    pub async fn update_weight(&self, id: Uuid, delta: f32) -> Result<()> {
        let mut index = self.index.write().await;
        
        if let Some(entry) = index.get_mut(id) {
            entry.update_weight(delta);
            
            let tier = self.tier_manager.determine_tier(entry).await;
            drop(index);
            
            let entry = self.retrieve(id).await?.ok_or_else(|| Error::MemoryNotFound(id.to_string()))?;
            self.persist_memory(&entry, tier).await?;
        }
        
        Ok(())
    }

    pub async fn update_semantic_vector(&self, id: Uuid, vector: Vec<f32>) -> Result<()> {
        let mut index = self.index.write().await;
        index.update_semantic_vector(id, vector)
    }

    pub async fn delete(&self, id: Uuid) -> Result<()> {
        let mut index = self.index.write().await;
        
        if let Some(entry) = index.remove(id) {
            self.tier_manager.remove_hot(id).await;
            
            for tier in [MemoryTier::Warm, MemoryTier::Cold, MemoryTier::Archive] {
                let path = self.tier_manager.get_entry_path(tier, id);
                if path.exists() {
                    fs::remove_file(path)?;
                    break;
                }
            }
        }
        
        Ok(())
    }

    pub async fn migrate_tier(&self, id: Uuid, from_tier: MemoryTier, to_tier: MemoryTier) -> Result<()> {
        let entry = self.retrieve(id).await?.ok_or_else(|| Error::MemoryNotFound(id.to_string()))?;
        
        let old_path = self.tier_manager.get_entry_path(from_tier, id);
        if old_path.exists() {
            fs::remove_file(&old_path)?;
        }
        
        self.persist_memory(&entry, to_tier).await?;
        
        Ok(())
    }

    pub async fn run_tier_maintenance(&self) -> Result<()> {
        let ids: Vec<Uuid> = {
            let index = self.index.read().await;
            index.get_all_ids()
        };
        
        for id in ids {
            if let Some(entry) = self.retrieve(id).await? {
                let current_tier = self.tier_manager.determine_tier(&entry).await;
                
                if self.tier_manager.should_promote(&entry, current_tier).await {
                    let new_tier = match current_tier {
                        MemoryTier::Archive => MemoryTier::Cold,
                        MemoryTier::Cold => MemoryTier::Warm,
                        MemoryTier::Warm => MemoryTier::Hot,
                        MemoryTier::Hot => MemoryTier::Hot,
                    };
                    
                    if new_tier != current_tier {
                        self.migrate_tier(id, current_tier, new_tier).await?;
                    }
                } else if self.tier_manager.should_demote(&entry, current_tier).await {
                    let new_tier = match current_tier {
                        MemoryTier::Hot => MemoryTier::Warm,
                        MemoryTier::Warm => MemoryTier::Cold,
                        MemoryTier::Cold => MemoryTier::Archive,
                        MemoryTier::Archive => MemoryTier::Archive,
                    };
                    
                    if new_tier != current_tier {
                        self.migrate_tier(id, current_tier, new_tier).await?;
                    }
                }
            }
        }
        
        Ok(())
    }

    pub async fn get_stats(&self) -> MemoryStats {
        let index = self.index.read().await;
        
        let mut stats = MemoryStats::default();
        stats.total_entries = index.len();
        
        for entry in index.get_all_ids().iter().filter_map(|id| index.get(*id)) {
            match entry.memory_type() {
                MemoryType::Language => stats.language_count += 1,
                MemoryType::ASVG => stats.asvg_count += 1,
                MemoryType::LS3D => stats.ls3d_count += 1,
                MemoryType::Spatiotemporal => stats.spatiotemporal_count += 1,
            }
            
            if entry.weight > 0.6 {
                stats.high_priority_count += 1;
            } else if entry.weight > 0.0 {
                stats.normal_priority_count += 1;
            } else if entry.weight > -0.3 {
                stats.low_priority_count += 1;
            } else {
                stats.disabled_count += 1;
            }
        }
        
        stats
    }

    pub async fn export(&self, output_path: &PathBuf) -> Result<()> {
        let index = self.index.read().await;
        let entries: Vec<&MemoryEntry> = index.get_all_ids()
            .iter()
            .filter_map(|id| index.get(*id))
            .collect();
        
        let data = bincode::serialize(&entries)?;
        fs::write(output_path, data)?;
        
        Ok(())
    }

    pub async fn import(&self, input_path: &PathBuf) -> Result<usize> {
        let data = fs::read(input_path)?;
        let entries: Vec<MemoryEntry> = bincode::deserialize(&data)?;
        
        let count = entries.len();
        for entry in entries {
            self.store(entry).await?;
        }
        
        Ok(count)
    }
}

#[derive(Debug, Clone, Default)]
pub struct MemoryStats {
    pub total_entries: usize,
    pub language_count: usize,
    pub asvg_count: usize,
    pub ls3d_count: usize,
    pub spatiotemporal_count: usize,
    pub high_priority_count: usize,
    pub normal_priority_count: usize,
    pub low_priority_count: usize,
    pub disabled_count: usize,
}

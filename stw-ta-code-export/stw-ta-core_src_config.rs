use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub memory: MemoryConfig,
    pub tensor: TensorConfig,
    pub scheduler: SchedulerConfig,
    pub encoder: EncoderConfig,
    pub crypto: CryptoConfig,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            memory: MemoryConfig::default(),
            tensor: TensorConfig::default(),
            scheduler: SchedulerConfig::default(),
            encoder: EncoderConfig::default(),
            crypto: CryptoConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryConfig {
    pub hot_memory_max_mb: usize,
    pub warm_memory_path: PathBuf,
    pub cold_memory_path: PathBuf,
    pub archive_memory_path: PathBuf,
    pub hot_weight_threshold: f32,
    pub warm_weight_threshold: f32,
    pub cold_days_threshold: u32,
    pub archive_days_threshold: u32,
    pub time_decay_lambda: f32,
    pub retrieval_alpha: f32,
    pub retrieval_beta: f32,
    pub retrieval_gamma: f32,
    pub retrieval_delta: f32,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            hot_memory_max_mb: 512,
            warm_memory_path: PathBuf::from("memory/warm"),
            cold_memory_path: PathBuf::from("memory/cold"),
            archive_memory_path: PathBuf::from("memory/archive"),
            hot_weight_threshold: 0.8,
            warm_weight_threshold: 0.3,
            cold_days_threshold: 30,
            archive_days_threshold: 365,
            time_decay_lambda: 0.1,
            retrieval_alpha: 0.25,
            retrieval_beta: 0.35,
            retrieval_gamma: 0.25,
            retrieval_delta: 0.15,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorConfig {
    pub default_device: DeviceType,
    pub default_dtype: DataType,
    pub max_threads: usize,
    pub enable_simd: bool,
}

impl Default for TensorConfig {
    fn default() -> Self {
        Self {
            default_device: DeviceType::CPU,
            default_dtype: DataType::Float32,
            max_threads: num_cpus::get(),
            enable_simd: true,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub enum DeviceType {
    CPU,
    CUDA(usize),
    Metal,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub enum DataType {
    Float32,
    Float16,
    BFloat16,
    Int32,
    Int64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerConfig {
    pub max_parallel_tasks: usize,
    pub task_timeout_ms: u64,
    pub queue_capacity: usize,
    pub enable_work_stealing: bool,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_parallel_tasks: num_cpus::get(),
            task_timeout_ms: 30000,
            queue_capacity: 1000,
            enable_work_stealing: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EncoderConfig {
    pub semantic_dim: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub image_patch_size: usize,
    pub image_embed_dim: usize,
}

impl Default for EncoderConfig {
    fn default() -> Self {
        Self {
            semantic_dim: 768,
            vocab_size: 50000,
            max_seq_len: 4096,
            image_patch_size: 16,
            image_embed_dim: 768,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CryptoConfig {
    pub enable_encryption: bool,
    pub compression_level: u32,
}

impl Default for CryptoConfig {
    fn default() -> Self {
        Self {
            enable_encryption: true,
            compression_level: 4,
        }
    }
}

impl Config {
    pub fn load(path: &std::path::Path) -> crate::error::Result<Self> {
        let content = std::fs::read_to_string(path)?;
        let config: Config = toml::from_str(&content)
            .map_err(|e| crate::error::Error::Config(e.to_string()))?;
        Ok(config)
    }

    pub fn save(&self, path: &std::path::Path) -> crate::error::Result<()> {
        let content = toml::to_string_pretty(self)
            .map_err(|e| crate::error::Error::Config(e.to_string()))?;
        std::fs::write(path, content)?;
        Ok(())
    }
}

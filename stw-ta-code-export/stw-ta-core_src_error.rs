use thiserror::Error;

#[derive(Error, Debug)]
pub enum Error {
    #[error("Tensor error: {0}")]
    Tensor(String),
    
    #[error("Memory error: {0}")]
    Memory(String),
    
    #[error("Format error: {0}")]
    Format(String),
    
    #[error("Encoding error: {0}")]
    Encoding(String),
    
    #[error("Scheduling error: {0}")]
    Scheduling(String),
    
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    
    #[error("Serialization error: {0}")]
    Serialization(#[from] bincode::Error),
    
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    
    #[error("Crypto error: {0}")]
    Crypto(String),
    
    #[error("Invalid weight value: {0}")]
    InvalidWeight(f32),
    
    #[error("Thought unit not found: {0}")]
    ThoughtNotFound(String),
    
    #[error("Memory entry not found: {0}")]
    MemoryNotFound(String),
    
    #[error("Invalid operation: {0}")]
    InvalidOperation(String),
    
    #[error("Resource exhausted: {0}")]
    ResourceExhausted(String),
    
    #[error("Configuration error: {0}")]
    Config(String),
}

pub type Result<T> = std::result::Result<T, Error>;

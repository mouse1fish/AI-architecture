pub mod tensor;
pub mod memory;
pub mod formats;
pub mod thought;
pub mod encoder;
pub mod scheduler;
pub mod main_thought;
pub mod config;
pub mod error;
pub mod crypto;

pub use tensor::{Tensor, TensorOps, Autograd};
pub use memory::{MemoryStore, MemoryTier, MemoryEntry};
pub use formats::{ASVGFormat, LS3DFormat};
pub use thought::{ThoughtUnit, ThoughtType, WeightSystem};
pub use encoder::{MultiModalEncoder, SemanticSpace};
pub use scheduler::{ParallelScheduler, TaskQueue};
pub use main_thought::{MainThought, UserInput, ProcessingResult};
pub use config::Config;
pub use error::Error;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const ASVG_MAGIC: u32 = 0x41535647;
pub const LS3D_MAGIC: u32 = 0x4C533344;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::sync::Arc;
use stw_ta_core::{
    Config, MainThought, UserInput, ASVGFormat, LS3DFormat,
    formats::{ASVGElement, ASVGGeometry, ASVGColor, LS3DPrimitive, PrimitiveType, Transform},
};
use tokio::sync::RwLock;

#[pyclass]
pub struct STWTA {
    inner: Arc<RwLock<MainThought>>,
}

#[pymethods]
impl STWTA {
    #[new]
    fn new() -> PyResult<Self> {
        let config = Config::default();
        let main_thought = MainThought::new(config);
        
        Ok(Self {
            inner: Arc::new(RwLock::new(main_thought)),
        })
    }
    
    fn initialize(&self, py: Python) -> PyResult<()> {
        let inner = self.inner.clone();
        pyo3_asyncio::tokio::run(py, async move {
            inner.write().await.initialize().await
                .map_err(|e| pyo3::PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
            Ok(())
        })
    }
    
    fn process_text(&self, py: Python, text: &str) -> PyResult<PyProcessingResult> {
        let inner = self.inner.clone();
        let text = text.to_string();
        
        pyo3_asyncio::tokio::run(py, async move {
            let result = inner.read().await
                .process_input(UserInput::text(&text))
                .await
                .map_err(|e| pyo3::PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
            
            Ok(PyProcessingResult {
                response: result.response,
                thought_id: result.thought_id.to_string(),
                relevant_memories: result.relevant_memories.iter().map(|id| id.to_string()).collect(),
            })
        })
    }
    
    fn process_image(&self, py: Python, pixels: Vec<u8>, width: usize, height: usize) -> PyResult<PyProcessingResult> {
        let inner = self.inner.clone();
        
        pyo3_asyncio::tokio::run(py, async move {
            let result = inner.read().await
                .process_input(UserInput::image(pixels, width, height))
                .await
                .map_err(|e| pyo3::PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
            
            Ok(PyProcessingResult {
                response: result.response,
                thought_id: result.thought_id.to_string(),
                relevant_memories: result.relevant_memories.iter().map(|id| id.to_string()).collect(),
            })
        })
    }
    
    fn process_command(&self, py: Python, command: &str) -> PyResult<PyProcessingResult> {
        let inner = self.inner.clone();
        let command = command.to_string();
        
        pyo3_asyncio::tokio::run(py, async move {
            let result = inner.read().await
                .process_input(UserInput::command(&command))
                .await
                .map_err(|e| pyo3::PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
            
            Ok(PyProcessingResult {
                response: result.response,
                thought_id: result.thought_id.to_string(),
                relevant_memories: result.relevant_memories.iter().map(|id| id.to_string()).collect(),
            })
        })
    }
    
    fn generate_3d(&self, py: Python, description: &str) -> PyResult<PyLS3DScene> {
        let inner = self.inner.clone();
        let description = description.to_string();
        
        pyo3_asyncio::tokio::run(py, async move {
            let scene = inner.read().await
                .generate_3d_from_text(&description)
                .await
                .map_err(|e| pyo3::PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
            
            Ok(PyLS3DScene::from_scene(scene))
        })
    }
    
    fn image_to_3d(&self, py: Python, pixels: Vec<u8>, width: usize, height: usize) -> PyResult<PyLS3DScene> {
        let inner = self.inner.clone();
        
        pyo3_asyncio::tokio::run(py, async move {
            let scene = inner.read().await
                .process_image_to_3d(&pixels, width, height)
                .await
                .map_err(|e| pyo3::PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
            
            Ok(PyLS3DScene::from_scene(scene))
        })
    }
    
    fn get_stats(&self, py: Python) -> PyResult<PySystemStats> {
        let inner = self.inner.clone();
        
        pyo3_asyncio::tokio::run(py, async move {
            let stats = inner.read().await.get_stats().await;
            Ok(PySystemStats {
                total_memory_entries: stats.memory.total_entries,
                total_thoughts: stats.thoughts.total_count,
                pending_tasks: stats.scheduler.pending_tasks,
                running_tasks: stats.scheduler.running_tasks,
            })
        })
    }
    
    fn shutdown(&self, py: Python) -> PyResult<()> {
        let inner = self.inner.clone();
        
        pyo3_asyncio::tokio::run(py, async move {
            inner.read().await.shutdown().await
                .map_err(|e| pyo3::PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
            Ok(())
        })
    }
}

#[pyclass]
#[derive(Clone)]
pub struct PyProcessingResult {
    #[pyo3(get)]
    pub response: String,
    #[pyo3(get)]
    pub thought_id: String,
    #[pyo3(get)]
    pub relevant_memories: Vec<String>,
}

#[pyclass]
#[derive(Clone)]
pub struct PyLS3DScene {
    #[pyo3(get)]
    pub primitives: Vec<PyLS3DPrimitive>,
    #[pyo3(get)]
    pub scene_id: String,
}

impl PyLS3DScene {
    fn from_scene(scene: LS3DFormat) -> Self {
        Self {
            primitives: scene.primitives.iter().map(|p| PyLS3DPrimitive::from_primitive(p)).collect(),
            scene_id: scene.metadata.id.to_string(),
        }
    }
}

#[pyclass]
#[derive(Clone)]
pub struct PyLS3DPrimitive {
    #[pyo3(get)]
    pub id: u32,
    #[pyo3(get)]
    pub label: String,
    #[pyo3(get)]
    pub primitive_type: String,
    #[pyo3(get)]
    pub position: (f32, f32, f32),
    #[pyo3(get)]
    pub scale: (f32, f32, f32),
    #[pyo3(get)]
    pub color: (u8, u8, u8),
}

impl PyLS3DPrimitive {
    fn from_primitive(p: &LS3DPrimitive) -> Self {
        Self {
            id: p.id,
            label: p.label.clone(),
            primitive_type: p.primitive_type.as_str().to_string(),
            position: (p.transform.position[0], p.transform.position[1], p.transform.position[2]),
            scale: (p.transform.scale[0], p.transform.scale[1], p.transform.scale[2]),
            color: (p.color.r, p.color.g, p.color.b),
        }
    }
}

#[pyclass]
#[derive(Clone)]
pub struct PySystemStats {
    #[pyo3(get)]
    pub total_memory_entries: usize,
    #[pyo3(get)]
    pub total_thoughts: usize,
    #[pyo3(get)]
    pub pending_tasks: usize,
    #[pyo3(get)]
    pub running_tasks: usize,
}

#[pymodule]
fn stw_ta(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_class::<STWTA>()?;
    m.add_class::<PyProcessingResult>()?;
    m.add_class::<PyLS3DScene>()?;
    m.add_class::<PyLS3DPrimitive>()?;
    m.add_class::<PySystemStats>()?;
    Ok(())
}

use crate::config::DataType;
use crate::error::{Error, Result};
use ndarray::{ArrayD, ArrayViewD, IxDyn};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::sync::Arc;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorData {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
    pub dtype: DataType,
}

#[derive(Debug, Clone)]
pub struct Tensor {
    id: u64,
    data: Arc<TensorData>,
    ndarray: ArrayD<f32>,
    requires_grad: bool,
    grad: Option<Arc<Tensor>>,
    grad_fn: Option<String>,
}

static TENSOR_ID_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Tensor {
    pub fn new(shape: Vec<usize>, dtype: DataType) -> Self {
        let total_elements: usize = shape.iter().product();
        let data = vec![0.0; total_elements];
        Self::from_data(shape, data, dtype)
    }

    pub fn from_data(shape: Vec<usize>, data: Vec<f32>, dtype: DataType) -> Self {
        let total_elements: usize = shape.iter().product();
        if data.len() != total_elements {
            panic!(
                "Data length {} does not match shape {:?} (expected {})",
                data.len(),
                shape,
                total_elements
            );
        }
        
        let ndarray = ArrayD::from_shape_vec(IxDyn(&shape), data.clone())
            .expect("Failed to create ndarray");
        
        let tensor_data = TensorData {
            shape: shape.clone(),
            data,
            dtype,
        };
        
        let id = TENSOR_ID_COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        
        Self {
            id,
            data: Arc::new(tensor_data),
            ndarray,
            requires_grad: false,
            grad: None,
            grad_fn: None,
        }
    }

    pub fn zeros(shape: Vec<usize>) -> Self {
        Self::new(shape, DataType::Float32)
    }

    pub fn ones(shape: Vec<usize>) -> Self {
        let total_elements: usize = shape.iter().product();
        let data = vec![1.0; total_elements];
        Self::from_data(shape, data, DataType::Float32)
    }

    pub fn randn(shape: Vec<usize>) -> Self {
        use rand::distributions::{Distribution, Normal};
        use rand::thread_rng;
        
        let total_elements: usize = shape.iter().product();
        let normal = Normal::new(0.0, 1.0).unwrap();
        let mut rng = thread_rng();
        let data: Vec<f32> = (0..total_elements)
            .map(|_| normal.sample(&mut rng) as f32)
            .collect();
        
        Self::from_data(shape, data, DataType::Float32)
    }

    pub fn randn_scaled(shape: Vec<usize>, scale: f32) -> Self {
        use rand::distributions::{Distribution, Normal};
        use rand::thread_rng;
        
        let total_elements: usize = shape.iter().product();
        let normal = Normal::new(0.0, 1.0).unwrap();
        let mut rng = thread_rng();
        let data: Vec<f32> = (0..total_elements)
            .map(|_| (normal.sample(&mut rng) as f32) * scale)
            .collect();
        
        Self::from_data(shape, data, DataType::Float32)
    }

    pub fn uniform(shape: Vec<usize>, low: f32, high: f32) -> Self {
        use rand::distributions::{Distribution, Uniform};
        use rand::thread_rng;
        
        let total_elements: usize = shape.iter().product();
        let uniform = Uniform::new(low, high);
        let mut rng = thread_rng();
        let data: Vec<f32> = (0..total_elements)
            .map(|_| uniform.sample(&mut rng))
            .collect();
        
        Self::from_data(shape, data, DataType::Float32)
    }

    pub fn xavier_init(shape: Vec<usize>) -> Self {
        let fan_in = if shape.len() > 1 { shape[shape.len() - 2] } else { shape[0] };
        let fan_out = if shape.len() > 1 { shape[shape.len() - 1] } else { shape[0] };
        let scale = (2.0 / (fan_in + fan_out) as f32).sqrt();
        Self::randn_scaled(shape, scale)
    }

    pub fn he_init(shape: Vec<usize>) -> Self {
        let fan_in = if shape.len() > 1 { shape[shape.len() - 2] } else { shape[0] };
        let scale = (2.0 / fan_in as f32).sqrt();
        Self::randn_scaled(shape, scale)
    }

    pub fn shape(&self) -> &[usize] {
        &self.data.shape
    }

    pub fn ndim(&self) -> usize {
        self.data.shape.len()
    }

    pub fn size(&self) -> usize {
        self.data.data.len()
    }

    pub fn dtype(&self) -> DataType {
        self.data.dtype
    }

    pub fn data(&self) -> &[f32] {
        &self.data.data
    }

    pub fn data_mut(&mut self) -> Result<&mut Vec<f32>> {
        Arc::get_mut(&mut self.data)
            .map(|d| &mut d.data)
            .ok_or_else(|| Error::Tensor("Cannot get mutable reference to shared data".into()))
    }

    pub fn ndarray(&self) -> &ArrayD<f32> {
        &self.ndarray
    }

    pub fn ndarray_mut(&mut self) -> &mut ArrayD<f32> {
        &mut self.ndarray
    }

    pub fn requires_grad(&self) -> bool {
        self.requires_grad
    }

    pub fn set_requires_grad(&mut self, requires_grad: bool) {
        self.requires_grad = requires_grad;
    }

    pub fn grad(&self) -> Option<&Tensor> {
        self.grad.as_ref().map(|g| g.as_ref())
    }

    pub fn set_grad(&mut self, grad: Tensor) {
        self.grad = Some(Arc::new(grad));
    }

    pub fn grad_fn(&self) -> Option<&str> {
        self.grad_fn.as_deref()
    }

    pub fn set_grad_fn(&mut self, grad_fn: String) {
        self.grad_fn = Some(grad_fn);
    }

    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn reshape(&self, new_shape: Vec<usize>) -> Result<Self> {
        let new_size: usize = new_shape.iter().product();
        if new_size != self.size() {
            return Err(Error::Tensor(format!(
                "Cannot reshape tensor of size {} to shape {:?}",
                self.size(),
                new_shape
            )));
        }
        
        Ok(Self::from_data(new_shape, self.data.data.clone(), self.data.dtype))
    }

    pub fn flatten(&self) -> Self {
        let total: usize = self.shape().iter().product();
        self.reshape(vec![total]).unwrap()
    }

    pub fn transpose(&self) -> Result<Self> {
        if self.ndim() != 2 {
            return Err(Error::Tensor("Transpose only supported for 2D tensors".into()));
        }
        
        let (rows, cols) = (self.shape()[0], self.shape()[1]);
        let mut new_data = vec![0.0; rows * cols];
        
        for i in 0..rows {
            for j in 0..cols {
                new_data[j * rows + i] = self.data.data[i * cols + j];
            }
        }
        
        Ok(Self::from_data(vec![cols, rows], new_data, self.data.dtype))
    }

    pub fn to_vec(&self) -> Vec<f32> {
        self.data.data.clone()
    }

    pub fn to_2d(&self) -> Result<Vec<Vec<f32>>> {
        if self.ndim() != 2 {
            return Err(Error::Tensor("Tensor is not 2D".into()));
        }
        
        let (rows, cols) = (self.shape()[0], self.shape()[1]);
        let mut result = vec![vec![0.0; cols]; rows];
        
        for i in 0..rows {
            for j in 0..cols {
                result[i][j] = self.data.data[i * cols + j];
            }
        }
        
        Ok(result)
    }

    pub fn item(&self) -> Result<f32> {
        if self.size() != 1 {
            return Err(Error::Tensor("item() only works for single-element tensors".into()));
        }
        Ok(self.data.data[0])
    }

    pub fn copy(&self) -> Self {
        Self::from_data(
            self.data.shape.clone(),
            self.data.data.clone(),
            self.data.dtype,
        )
    }
}

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tensor(shape={:?}, dtype={:?})", self.shape(), self.dtype())
    }
}

impl PartialEq for Tensor {
    fn eq(&self, other: &Self) -> bool {
        self.shape() == other.shape() && self.data() == other.data()
    }
}

impl std::ops::Add for Tensor {
    type Output = Result<Tensor>;

    fn add(self, other: Tensor) -> Result<Tensor> {
        crate::tensor::ops::add(&self, &other)
    }
}

impl std::ops::Add<&Tensor> for Tensor {
    type Output = Result<Tensor>;

    fn add(self, other: &Tensor) -> Result<Tensor> {
        crate::tensor::ops::add(&self, other)
    }
}

impl std::ops::Sub for Tensor {
    type Output = Result<Tensor>;

    fn sub(self, other: Tensor) -> Result<Tensor> {
        crate::tensor::ops::sub(&self, &other)
    }
}

impl std::ops::Mul for Tensor {
    type Output = Result<Tensor>;

    fn mul(self, other: Tensor) -> Result<Tensor> {
        crate::tensor::ops::mul(&self, &other)
    }
}

impl std::ops::Mul<f32> for Tensor {
    type Output = Tensor;

    fn mul(self, scalar: f32) -> Tensor {
        let data: Vec<f32> = self.data.data.iter().map(|&x| x * scalar).collect();
        Tensor::from_data(self.data.shape.clone(), data, self.data.dtype)
    }
}

impl std::ops::Div<f32> for Tensor {
    type Output = Tensor;

    fn div(self, scalar: f32) -> Tensor {
        let data: Vec<f32> = self.data.data.iter().map(|&x| x / scalar).collect();
        Tensor::from_data(self.data.shape.clone(), data, self.data.dtype)
    }
}

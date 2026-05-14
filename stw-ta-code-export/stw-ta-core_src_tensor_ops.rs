use crate::error::{Error, Result};
use crate::tensor::Tensor;
use rayon::prelude::*;

pub trait TensorOps {
    fn add(a: &Tensor, b: &Tensor) -> Result<Tensor>;
    fn sub(a: &Tensor, b: &Tensor) -> Result<Tensor>;
    fn mul(a: &Tensor, b: &Tensor) -> Result<Tensor>;
    fn div(a: &Tensor, b: &Tensor) -> Result<Tensor>;
    fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor>;
    fn relu(a: &Tensor) -> Tensor;
    fn sigmoid(a: &Tensor) -> Tensor;
    fn tanh(a: &Tensor) -> Tensor;
    fn softmax(a: &Tensor, dim: usize) -> Result<Tensor>;
    fn layer_norm(a: &Tensor, eps: f32) -> Result<Tensor>;
    fn sum(a: &Tensor, dim: Option<usize>) -> Result<Tensor>;
    fn mean(a: &Tensor, dim: Option<usize>) -> Result<Tensor>;
    fn max(a: &Tensor, dim: Option<usize>) -> Result<Tensor>;
    fn min(a: &Tensor, dim: Option<usize>) -> Result<Tensor>;
    fn exp(a: &Tensor) -> Tensor;
    fn log(a: &Tensor) -> Tensor;
    fn sqrt(a: &Tensor) -> Tensor;
    fn pow(a: &Tensor, power: f32) -> Tensor;
    fn neg(a: &Tensor) -> Tensor;
    fn abs(a: &Tensor) -> Tensor;
    fn clip(a: &Tensor, min: f32, max: f32) -> Tensor;
    fn concat(tensors: &[&Tensor], dim: usize) -> Result<Tensor>;
    fn split(a: &Tensor, dim: usize, sizes: &[usize]) -> Result<Vec<Tensor>>;
    fn gather(a: &Tensor, indices: &Tensor, dim: usize) -> Result<Tensor>;
    fn scatter(a: &Tensor, indices: &Tensor, src: &Tensor, dim: usize) -> Result<Tensor>;
}

pub fn add(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    broadcast_binary_op(a, b, |x, y| x + y)
}

pub fn sub(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    broadcast_binary_op(a, b, |x, y| x - y)
}

pub fn mul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    broadcast_binary_op(a, b, |x, y| x * y)
}

pub fn div(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    broadcast_binary_op(a, b, |x, y| x / y)
}

pub fn broadcast_binary_op<F>(a: &Tensor, b: &Tensor, op: F) -> Result<Tensor>
where
    F: Fn(f32, f32) -> f32 + Sync + Send,
{
    let result_shape = broadcast_shape(a.shape(), b.shape())?;
    let result_size: usize = result_shape.iter().product();
    let mut result_data = vec![0.0; result_size];
    
    let a_data = a.data();
    let b_data = b.data();
    let a_shape = a.shape();
    let b_shape = b.shape();
    
    result_data.par_iter_mut().enumerate().for_each(|(i, val)| {
        let a_idx = broadcast_index(i, &result_shape, a_shape);
        let b_idx = broadcast_index(i, &result_shape, b_shape);
        *val = op(a_data[a_idx], b_data[b_idx]);
    });
    
    Ok(Tensor::from_data(result_shape, result_data, a.dtype()))
}

fn broadcast_shape(shape_a: &[usize], shape_b: &[usize]) -> Result<Vec<usize>> {
    let max_len = shape_a.len().max(shape_b.len());
    let mut result = Vec::with_capacity(max_len);
    
    let a_padded: Vec<usize> = std::iter::repeat(1)
        .take(max_len - shape_a.len())
        .chain(shape_a.iter().cloned())
        .collect();
    
    let b_padded: Vec<usize> = std::iter::repeat(1)
        .take(max_len - shape_b.len())
        .chain(shape_b.iter().cloned())
        .collect();
    
    for (a, b) in a_padded.iter().zip(b_padded.iter()) {
        if *a == *b || *a == 1 || *b == 1 {
            result.push((*a).max(*b));
        } else {
            return Err(Error::Tensor(format!(
                "Cannot broadcast shapes {:?} and {:?}",
                shape_a, shape_b
            )));
        }
    }
    
    Ok(result)
}

fn broadcast_index(result_idx: usize, result_shape: &[usize], original_shape: &[usize]) -> usize {
    let max_len = result_shape.len();
    let pad_len = max_len - original_shape.len();
    
    let mut result_coords = vec![0usize; max_len];
    let mut temp = result_idx;
    for i in (0..max_len).rev() {
        result_coords[i] = temp % result_shape[i];
        temp /= result_shape[i];
    }
    
    let mut original_idx = 0;
    let mut multiplier = 1;
    for i in (0..original_shape.len()).rev() {
        let coord = if original_shape[i] == 1 {
            0
        } else {
            result_coords[i + pad_len]
        };
        original_idx += coord * multiplier;
        multiplier *= original_shape[i];
    }
    
    original_idx
}

pub fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    if a.ndim() < 2 || b.ndim() < 2 {
        return Err(Error::Tensor("matmul requires at least 2D tensors".into()));
    }
    
    let a_shape = a.shape();
    let b_shape = b.shape();
    
    let k_a = a_shape[a_shape.len() - 1];
    let k_b = b_shape[b_shape.len() - 2];
    
    if k_a != k_b {
        return Err(Error::Tensor(format!(
            "matmul shape mismatch: {:?} @ {:?}",
            a_shape, b_shape
        )));
    }
    
    let m = a_shape[a_shape.len() - 2];
    let n = b_shape[b_shape.len() - 1];
    let k = k_a;
    
    let batch_dims: Vec<usize> = if a_shape.len() > 2 || b_shape.len() > 2 {
        let a_batch: &[usize] = &a_shape[..a_shape.len() - 2];
        let b_batch: &[usize] = &b_shape[..b_shape.len() - 2];
        broadcast_shape(a_batch, b_batch)?
    } else {
        vec![]
    };
    
    let mut result_shape = batch_dims.clone();
    result_shape.push(m);
    result_shape.push(n);
    
    let batch_size: usize = if batch_dims.is_empty() { 1 } else { batch_dims.iter().product() };
    let result_size = batch_size * m * n;
    let mut result_data = vec![0.0; result_size];
    
    let a_data = a.data();
    let b_data = b.data();
    
    for batch in 0..batch_size {
        let a_offset = batch * m * k;
        let b_offset = batch * k * n;
        let r_offset = batch * m * n;
        
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0;
                for l in 0..k {
                    sum += a_data[a_offset + i * k + l] * b_data[b_offset + l * n + j];
                }
                result_data[r_offset + i * n + j] = sum;
            }
        }
    }
    
    Ok(Tensor::from_data(result_shape, result_data, a.dtype()))
}

pub fn relu(a: &Tensor) -> Tensor {
    let data: Vec<f32> = a.data().par_iter().map(|&x| x.max(0.0)).collect();
    Tensor::from_data(a.shape().to_vec(), data, a.dtype())
}

pub fn relu_backward(grad_output: &Tensor, input: &Tensor) -> Tensor {
    let data: Vec<f32> = grad_output
        .data()
        .par_iter()
        .zip(input.data().par_iter())
        .map(|(&g, &x)| if x > 0.0 { g } else { 0.0 })
        .collect();
    Tensor::from_data(grad_output.shape().to_vec(), data, grad_output.dtype())
}

pub fn sigmoid(a: &Tensor) -> Tensor {
    let data: Vec<f32> = a.data().par_iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();
    Tensor::from_data(a.shape().to_vec(), data, a.dtype())
}

pub fn sigmoid_backward(grad_output: &Tensor, output: &Tensor) -> Tensor {
    let data: Vec<f32> = grad_output
        .data()
        .par_iter()
        .zip(output.data().par_iter())
        .map(|(&g, &s)| g * s * (1.0 - s))
        .collect();
    Tensor::from_data(grad_output.shape().to_vec(), data, grad_output.dtype())
}

pub fn tanh(a: &Tensor) -> Tensor {
    let data: Vec<f32> = a.data().par_iter().map(|&x| x.tanh()).collect();
    Tensor::from_data(a.shape().to_vec(), data, a.dtype())
}

pub fn tanh_backward(grad_output: &Tensor, output: &Tensor) -> Tensor {
    let data: Vec<f32> = grad_output
        .data()
        .par_iter()
        .zip(output.data().par_iter())
        .map(|(&g, &t)| g * (1.0 - t * t))
        .collect();
    Tensor::from_data(grad_output.shape().to_vec(), data, grad_output.dtype())
}

pub fn softmax(a: &Tensor, dim: usize) -> Result<Tensor> {
    if dim >= a.ndim() {
        return Err(Error::Tensor(format!("Invalid dim {} for tensor with {} dims", dim, a.ndim())));
    }
    
    let shape = a.shape();
    let dim_size = shape[dim];
    
    let outer_size: usize = shape[..dim].iter().product();
    let inner_size: usize = shape[dim + 1..].iter().product();
    let total_size = outer_size * inner_size;
    
    let mut result_data = a.data().to_vec();
    let a_data = a.data();
    
    for outer in 0..outer_size {
        for inner in 0..inner_size {
            let base_idx = outer * dim_size * inner_size + inner;
            
            let mut max_val = f32::NEG_INFINITY;
            for d in 0..dim_size {
                let idx = base_idx + d * inner_size;
                max_val = max_val.max(a_data[idx]);
            }
            
            let mut sum_exp = 0.0;
            for d in 0..dim_size {
                let idx = base_idx + d * inner_size;
                let exp_val = (a_data[idx] - max_val).exp();
                result_data[idx] = exp_val;
                sum_exp += exp_val;
            }
            
            for d in 0..dim_size {
                let idx = base_idx + d * inner_size;
                result_data[idx] /= sum_exp;
            }
        }
    }
    
    Ok(Tensor::from_data(shape.to_vec(), result_data, a.dtype()))
}

pub fn softmax_backward(grad_output: &Tensor, output: &Tensor, dim: usize) -> Result<Tensor> {
    let shape = output.shape();
    let dim_size = shape[dim];
    
    let outer_size: usize = shape[..dim].iter().product();
    let inner_size: usize = shape[dim + 1..].iter().product();
    
    let mut grad_input = vec![0.0; output.size()];
    
    let grad_data = grad_output.data();
    let output_data = output.data();
    
    for outer in 0..outer_size {
        for inner in 0..inner_size {
            let base_idx = outer * dim_size * inner_size + inner;
            
            let mut dot_product = 0.0;
            for d in 0..dim_size {
                let idx = base_idx + d * inner_size;
                dot_product += grad_data[idx] * output_data[idx];
            }
            
            for d in 0..dim_size {
                let idx = base_idx + d * inner_size;
                grad_input[idx] = output_data[idx] * (grad_data[idx] - dot_product);
            }
        }
    }
    
    Ok(Tensor::from_data(shape.to_vec(), grad_input, output.dtype()))
}

pub fn layer_norm(a: &Tensor, eps: f32) -> Result<Tensor> {
    if a.ndim() < 1 {
        return Err(Error::Tensor("layer_norm requires at least 1D tensor".into()));
    }
    
    let shape = a.shape();
    let last_dim = shape[shape.len() - 1];
    let num_features: usize = shape[..shape.len() - 1].iter().product();
    
    let mut result_data = vec![0.0; a.size()];
    let a_data = a.data();
    
    for i in 0..num_features {
        let start = i * last_dim;
        let end = start + last_dim;
        
        let mean: f32 = a_data[start..end].iter().sum::<f32>() / last_dim as f32;
        let var: f32 = a_data[start..end].iter().map(|&x| (x - mean).powi(2)).sum::<f32>() / last_dim as f32;
        let std = (var + eps).sqrt();
        
        for j in 0..last_dim {
            result_data[start + j] = (a_data[start + j] - mean) / std;
        }
    }
    
    Ok(Tensor::from_data(shape.to_vec(), result_data, a.dtype()))
}

pub fn sum(a: &Tensor, dim: Option<usize>) -> Result<Tensor> {
    match dim {
        Some(d) => sum_dim(a, d),
        None => {
            let sum: f32 = a.data().iter().sum();
            Ok(Tensor::from_data(vec![1], vec![sum], a.dtype()))
        }
    }
}

fn sum_dim(a: &Tensor, dim: usize) -> Result<Tensor> {
    if dim >= a.ndim() {
        return Err(Error::Tensor(format!("Invalid dim {} for tensor with {} dims", dim, a.ndim())));
    }
    
    let shape = a.shape();
    let mut result_shape: Vec<usize> = shape.to_vec();
    result_shape[dim] = 1;
    
    let dim_size = shape[dim];
    let outer_size: usize = shape[..dim].iter().product();
    let inner_size: usize = shape[dim + 1..].iter().product();
    
    let mut result_data = vec![0.0; outer_size * inner_size];
    let a_data = a.data();
    
    for outer in 0..outer_size {
        for inner in 0..inner_size {
            let mut sum = 0.0;
            for d in 0..dim_size {
                let idx = outer * dim_size * inner_size + d * inner_size + inner;
                sum += a_data[idx];
            }
            result_data[outer * inner_size + inner] = sum;
        }
    }
    
    Ok(Tensor::from_data(result_shape, result_data, a.dtype()))
}

pub fn mean(a: &Tensor, dim: Option<usize>) -> Result<Tensor> {
    match dim {
        Some(d) => {
            let sum_result = sum_dim(a, d)?;
            let dim_size = a.shape()[d] as f32;
            let data: Vec<f32> = sum_result.data().iter().map(|&x| x / dim_size).collect();
            Ok(Tensor::from_data(sum_result.shape().to_vec(), data, a.dtype()))
        }
        None => {
            let sum: f32 = a.data().iter().sum();
            let mean = sum / a.size() as f32;
            Ok(Tensor::from_data(vec![1], vec![mean], a.dtype()))
        }
    }
}

pub fn max(a: &Tensor, dim: Option<usize>) -> Result<Tensor> {
    match dim {
        Some(d) => max_dim(a, d),
        None => {
            let max_val = a.data().iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            Ok(Tensor::from_data(vec![1], vec![max_val], a.dtype()))
        }
    }
}

fn max_dim(a: &Tensor, dim: usize) -> Result<Tensor> {
    if dim >= a.ndim() {
        return Err(Error::Tensor(format!("Invalid dim {} for tensor with {} dims", dim, a.ndim())));
    }
    
    let shape = a.shape();
    let mut result_shape: Vec<usize> = shape.to_vec();
    result_shape[dim] = 1;
    
    let dim_size = shape[dim];
    let outer_size: usize = shape[..dim].iter().product();
    let inner_size: usize = shape[dim + 1..].iter().product();
    
    let mut result_data = vec![f32::NEG_INFINITY; outer_size * inner_size];
    let a_data = a.data();
    
    for outer in 0..outer_size {
        for inner in 0..inner_size {
            let mut max_val = f32::NEG_INFINITY;
            for d in 0..dim_size {
                let idx = outer * dim_size * inner_size + d * inner_size + inner;
                max_val = max_val.max(a_data[idx]);
            }
            result_data[outer * inner_size + inner] = max_val;
        }
    }
    
    Ok(Tensor::from_data(result_shape, result_data, a.dtype()))
}

pub fn min(a: &Tensor, dim: Option<usize>) -> Result<Tensor> {
    match dim {
        Some(d) => min_dim(a, d),
        None => {
            let min_val = a.data().iter().cloned().fold(f32::INFINITY, f32::min);
            Ok(Tensor::from_data(vec![1], vec![min_val], a.dtype()))
        }
    }
}

fn min_dim(a: &Tensor, dim: usize) -> Result<Tensor> {
    if dim >= a.ndim() {
        return Err(Error::Tensor(format!("Invalid dim {} for tensor with {} dims", dim, a.ndim())));
    }
    
    let shape = a.shape();
    let mut result_shape: Vec<usize> = shape.to_vec();
    result_shape[dim] = 1;
    
    let dim_size = shape[dim];
    let outer_size: usize = shape[..dim].iter().product();
    let inner_size: usize = shape[dim + 1..].iter().product();
    
    let mut result_data = vec![f32::INFINITY; outer_size * inner_size];
    let a_data = a.data();
    
    for outer in 0..outer_size {
        for inner in 0..inner_size {
            let mut min_val = f32::INFINITY;
            for d in 0..dim_size {
                let idx = outer * dim_size * inner_size + d * inner_size + inner;
                min_val = min_val.min(a_data[idx]);
            }
            result_data[outer * inner_size + inner] = min_val;
        }
    }
    
    Ok(Tensor::from_data(result_shape, result_data, a.dtype()))
}

pub fn exp(a: &Tensor) -> Tensor {
    let data: Vec<f32> = a.data().par_iter().map(|&x| x.exp()).collect();
    Tensor::from_data(a.shape().to_vec(), data, a.dtype())
}

pub fn log(a: &Tensor) -> Tensor {
    let data: Vec<f32> = a.data().par_iter().map(|&x| x.ln()).collect();
    Tensor::from_data(a.shape().to_vec(), data, a.dtype())
}

pub fn sqrt(a: &Tensor) -> Tensor {
    let data: Vec<f32> = a.data().par_iter().map(|&x| x.sqrt()).collect();
    Tensor::from_data(a.shape().to_vec(), data, a.dtype())
}

pub fn pow(a: &Tensor, power: f32) -> Tensor {
    let data: Vec<f32> = a.data().par_iter().map(|&x| x.powf(power)).collect();
    Tensor::from_data(a.shape().to_vec(), data, a.dtype())
}

pub fn neg(a: &Tensor) -> Tensor {
    let data: Vec<f32> = a.data().par_iter().map(|&x| -x).collect();
    Tensor::from_data(a.shape().to_vec(), data, a.dtype())
}

pub fn abs(a: &Tensor) -> Tensor {
    let data: Vec<f32> = a.data().par_iter().map(|&x| x.abs()).collect();
    Tensor::from_data(a.shape().to_vec(), data, a.dtype())
}

pub fn clip(a: &Tensor, min_val: f32, max_val: f32) -> Tensor {
    let data: Vec<f32> = a.data().par_iter().map(|&x| x.clamp(min_val, max_val)).collect();
    Tensor::from_data(a.shape().to_vec(), data, a.dtype())
}

pub fn concat(tensors: &[&Tensor], dim: usize) -> Result<Tensor> {
    if tensors.is_empty() {
        return Err(Error::Tensor("Cannot concatenate empty tensor list".into()));
    }
    
    let first_shape = tensors[0].shape();
    if dim >= first_shape.len() {
        return Err(Error::Tensor(format!("Invalid dim {} for concatenation", dim)));
    }
    
    let mut total_dim_size = 0;
    for tensor in tensors {
        if tensor.ndim() != first_shape.len() {
            return Err(Error::Tensor("All tensors must have same number of dimensions".into()));
        }
        for (i, (&s1, &s2)) in first_shape.iter().zip(tensor.shape().iter()).enumerate() {
            if i != dim && s1 != s2 {
                return Err(Error::Tensor("All dimensions except concat dim must match".into()));
            }
        }
        total_dim_size += tensor.shape()[dim];
    }
    
    let mut result_shape = first_shape.to_vec();
    result_shape[dim] = total_dim_size;
    
    let total_size: usize = result_shape.iter().product();
    let mut result_data = vec![0.0; total_size];
    
    let inner_size: usize = first_shape[dim + 1..].iter().product();
    let outer_size: usize = first_shape[..dim].iter().product();
    
    let mut current_offset = 0;
    for tensor in tensors {
        let dim_size = tensor.shape()[dim];
        let src_data = tensor.data();
        
        for outer in 0..outer_size {
            for d in 0..dim_size {
                for inner in 0..inner_size {
                    let src_idx = outer * dim_size * inner_size + d * inner_size + inner;
                    let dst_idx = outer * total_dim_size * inner_size + (current_offset + d) * inner_size + inner;
                    result_data[dst_idx] = src_data[src_idx];
                }
            }
        }
        
        current_offset += dim_size;
    }
    
    Ok(Tensor::from_data(result_shape, result_data, tensors[0].dtype()))
}

pub fn split(a: &Tensor, dim: usize, sizes: &[usize]) -> Result<Vec<Tensor>> {
    let shape = a.shape();
    if dim >= shape.len() {
        return Err(Error::Tensor(format!("Invalid dim {} for split", dim)));
    }
    
    let total: usize = sizes.iter().sum();
    if total != shape[dim] {
        return Err(Error::Tensor(format!(
            "Split sizes {:?} don't match dimension size {}",
            sizes, shape[dim]
        )));
    }
    
    let mut results = Vec::with_capacity(sizes.len());
    let inner_size: usize = shape[dim + 1..].iter().product();
    let outer_size: usize = shape[..dim].iter().product();
    
    let mut current_offset = 0;
    for &size in sizes {
        let mut result_shape = shape.to_vec();
        result_shape[dim] = size;
        let result_size: usize = result_shape.iter().product();
        let mut result_data = vec![0.0; result_size];
        
        let src_data = a.data();
        
        for outer in 0..outer_size {
            for d in 0..size {
                for inner in 0..inner_size {
                    let src_idx = outer * shape[dim] * inner_size + (current_offset + d) * inner_size + inner;
                    let dst_idx = outer * size * inner_size + d * inner_size + inner;
                    result_data[dst_idx] = src_data[src_idx];
                }
            }
        }
        
        results.push(Tensor::from_data(result_shape, result_data, a.dtype()));
        current_offset += size;
    }
    
    Ok(results)
}

pub fn gelu(a: &Tensor) -> Tensor {
    let data: Vec<f32> = a
        .data()
        .par_iter()
        .map(|&x| {
            let cdf = 0.5 * (1.0 + (x * std::f32::consts::FRAC_2_SQRT_PI * 0.5).tanh());
            x * cdf
        })
        .collect();
    Tensor::from_data(a.shape().to_vec(), data, a.dtype())
}

pub fn silu(a: &Tensor) -> Tensor {
    let data: Vec<f32> = a
        .data()
        .par_iter()
        .map(|&x| x / (1.0 + (-x).exp()))
        .collect();
    Tensor::from_data(a.shape().to_vec(), data, a.dtype())
}

pub fn dropout(a: &Tensor, p: f32, training: bool) -> Tensor {
    if !training || p == 0.0 {
        return a.copy();
    }
    
    use rand::distributions::{Distribution, Uniform};
    use rand::thread_rng;
    
    let mut rng = thread_rng();
    let uniform = Uniform::new(0.0, 1.0);
    let scale = 1.0 / (1.0 - p);
    
    let data: Vec<f32> = a
        .data()
        .iter()
        .map(|&x| if uniform.sample(&mut rng) > p { x * scale } else { 0.0 })
        .collect();
    
    Tensor::from_data(a.shape().to_vec(), data, a.dtype())
}

pub fn cosine_similarity(a: &Tensor, b: &Tensor, dim: usize) -> Result<Tensor> {
    let a_norm = sqrt(&sum(&mul(a, a)?, Some(dim))?)?;
    let b_norm = sqrt(&sum(&mul(b, b)?, Some(dim))?)?;
    let dot = sum(&mul(a, b)?, Some(dim))?;
    div(&dot, &mul(&a_norm, &b_norm)?)
}

pub fn cross_entropy_loss(logits: &Tensor, targets: &Tensor, dim: usize) -> Result<Tensor> {
    let log_probs = log(&softmax(logits, dim)?);
    let loss = neg(&mul(targets, &log_probs)?);
    mean(&loss, Some(dim))
}

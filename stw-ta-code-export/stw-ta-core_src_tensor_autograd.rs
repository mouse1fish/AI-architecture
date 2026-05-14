use crate::error::{Error, Result};
use crate::tensor::{Tensor, TensorOps};
use std::collections::HashMap;
use std::sync::{Arc, RwLock};

#[derive(Debug, Clone)]
pub struct Gradient {
    data: Tensor,
}

impl Gradient {
    pub fn new(tensor: Tensor) -> Self {
        Self { data: tensor }
    }

    pub fn zeros(shape: Vec<usize>) -> Self {
        Self {
            data: Tensor::zeros(shape),
        }
    }

    pub fn data(&self) -> &Tensor {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut Tensor {
        &mut self.data
    }

    pub fn accumulate(&mut self, other: &Gradient) -> Result<()> {
        self.data = crate::tensor::ops::add(&self.data, other.data())?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId(u64);

static NODE_ID_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl NodeId {
    pub fn new() -> Self {
        Self(NODE_ID_COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst))
    }
}

#[derive(Debug)]
pub enum Operation {
    Input,
    Add { a: NodeId, b: NodeId },
    Sub { a: NodeId, b: NodeId },
    Mul { a: NodeId, b: NodeId },
    Div { a: NodeId, b: NodeId },
    MatMul { a: NodeId, b: NodeId },
    ReLU { input: NodeId },
    Sigmoid { input: NodeId },
    Tanh { input: NodeId },
    Softmax { input: NodeId, dim: usize },
    LayerNorm { input: NodeId },
    Sum { input: NodeId, dim: Option<usize> },
    Mean { input: NodeId, dim: Option<usize> },
    Exp { input: NodeId },
    Log { input: NodeId },
    Neg { input: NodeId },
    Reshape { input: NodeId },
    Transpose { input: NodeId },
    Concat { inputs: Vec<NodeId>, dim: usize },
    Split { input: NodeId, dim: usize, index: usize },
    Embedding { input: NodeId, weights: NodeId },
    Linear { input: NodeId, weights: NodeId, bias: Option<NodeId> },
    Attention { query: NodeId, key: NodeId, value: NodeId },
    MultiHeadAttention {
        query: NodeId,
        key: NodeId,
        value: NodeId,
        weights_q: NodeId,
        weights_k: NodeId,
        weights_v: NodeId,
        weights_o: NodeId,
    },
}

#[derive(Debug)]
pub struct ComputeNode {
    id: NodeId,
    tensor: Tensor,
    operation: Operation,
    grad: Option<Gradient>,
}

impl ComputeNode {
    pub fn new(tensor: Tensor, operation: Operation) -> Self {
        Self {
            id: NodeId::new(),
            tensor,
            operation,
            grad: None,
        }
    }

    pub fn input(tensor: Tensor) -> Self {
        Self::new(tensor, Operation::Input)
    }
}

pub struct ComputationalGraph {
    nodes: RwLock<HashMap<NodeId, ComputeNode>>,
    root: Option<NodeId>,
}

impl ComputationalGraph {
    pub fn new() -> Self {
        Self {
            nodes: RwLock::new(HashMap::new()),
            root: None,
        }
    }

    pub fn add_input(&self, tensor: Tensor) -> NodeId {
        let node = ComputeNode::input(tensor);
        let id = node.id;
        self.nodes.write().unwrap().insert(id, node);
        id
    }

    pub fn add_node(&self, tensor: Tensor, operation: Operation) -> NodeId {
        let node = ComputeNode::new(tensor, operation);
        let id = node.id;
        self.nodes.write().unwrap().insert(id, node);
        id
    }

    pub fn set_root(&mut self, id: NodeId) {
        self.root = Some(id);
    }

    pub fn get_tensor(&self, id: NodeId) -> Option<Tensor> {
        self.nodes.read().unwrap().get(&id).map(|n| n.tensor.clone())
    }

    pub fn get_grad(&self, id: NodeId) -> Option<Gradient> {
        self.nodes
            .read()
            .unwrap()
            .get(&id)
            .and_then(|n| n.grad.clone())
    }

    pub fn set_grad(&self, id: NodeId, grad: Gradient) {
        if let Some(node) = self.nodes.write().unwrap().get_mut(&id) {
            node.grad = Some(grad);
        }
    }

    pub fn get_operation(&self, id: NodeId) -> Option<Operation> {
        self.nodes.read().unwrap().get(&id).map(|n| n.operation.clone())
    }

    pub fn backward(&self, loss_node_id: NodeId) -> Result<()> {
        let loss_tensor = self
            .get_tensor(loss_node_id)
            .ok_or_else(|| Error::Tensor("Loss node not found".into()))?;
        
        let grad = Gradient::new(Tensor::ones(loss_tensor.shape().to_vec()));
        self.set_grad(loss_node_id, grad);
        
        let mut topo_order = Vec::new();
        self.topological_sort(loss_node_id, &mut topo_order)?;
        
        for node_id in topo_order {
            self.backward_node(node_id)?;
        }
        
        Ok(())
    }

    fn topological_sort(&self, start: NodeId, order: &mut Vec<NodeId>) -> Result<()> {
        let mut visited = std::collections::HashSet::new();
        self.topological_sort_recursive(start, order, &mut visited)?;
        Ok(())
    }

    fn topological_sort_recursive(
        &self,
        node_id: NodeId,
        order: &mut Vec<NodeId>,
        visited: &mut std::collections::HashSet<NodeId>,
    ) -> Result<()> {
        if visited.contains(&node_id) {
            return Ok(());
        }
        visited.insert(node_id);
        
        let operation = self.get_operation(node_id);
        if let Some(op) = operation {
            let dependencies = self.get_operation_dependencies(&op);
            for dep_id in dependencies {
                self.topological_sort_recursive(dep_id, order, visited)?;
            }
        }
        
        order.push(node_id);
        Ok(())
    }

    fn get_operation_dependencies(&self, op: &Operation) -> Vec<NodeId> {
        match op {
            Operation::Input => vec![],
            Operation::Add { a, b } => vec![*a, *b],
            Operation::Sub { a, b } => vec![*a, *b],
            Operation::Mul { a, b } => vec![*a, *b],
            Operation::Div { a, b } => vec![*a, *b],
            Operation::MatMul { a, b } => vec![*a, *b],
            Operation::ReLU { input } => vec![*input],
            Operation::Sigmoid { input } => vec![*input],
            Operation::Tanh { input } => vec![*input],
            Operation::Softmax { input, .. } => vec![*input],
            Operation::LayerNorm { input } => vec![*input],
            Operation::Sum { input, .. } => vec![*input],
            Operation::Mean { input, .. } => vec![*input],
            Operation::Exp { input } => vec![*input],
            Operation::Log { input } => vec![*input],
            Operation::Neg { input } => vec![*input],
            Operation::Reshape { input } => vec![*input],
            Operation::Transpose { input } => vec![*input],
            Operation::Concat { inputs, .. } => inputs.clone(),
            Operation::Split { input, .. } => vec![*input],
            Operation::Embedding { input, weights } => vec![*input, *weights],
            Operation::Linear { input, weights, bias } => {
                let mut deps = vec![*input, *weights];
                if let Some(b) = bias {
                    deps.push(*b);
                }
                deps
            }
            Operation::Attention { query, key, value } => vec![*query, *key, *value],
            Operation::MultiHeadAttention {
                query,
                key,
                value,
                weights_q,
                weights_k,
                weights_v,
                weights_o,
            } => vec![*query, *key, *value, *weights_q, *weights_k, *weights_v, *weights_o],
        }
    }

    fn backward_node(&self, node_id: NodeId) -> Result<()> {
        let grad = self.get_grad(node_id);
        let operation = self.get_operation(node_id);
        
        if grad.is_none() || operation.is_none() {
            return Ok(());
        }
        
        let grad = grad.unwrap();
        let operation = operation.unwrap();
        
        match operation {
            Operation::Input => {}
            
            Operation::Add { a, b } => {
                self.accumulate_grad(a, &grad)?;
                self.accumulate_grad(b, &grad)?;
            }
            
            Operation::Sub { a, b } => {
                self.accumulate_grad(a, &grad)?;
                let neg_grad = Gradient::new(crate::tensor::ops::neg(grad.data()));
                self.accumulate_grad(b, &neg_grad)?;
            }
            
            Operation::Mul { a, b } => {
                let a_tensor = self.get_tensor(a).unwrap();
                let b_tensor = self.get_tensor(b).unwrap();
                
                let grad_a = Gradient::new(crate::tensor::ops::mul(grad.data(), &b_tensor)?);
                let grad_b = Gradient::new(crate::tensor::ops::mul(grad.data(), &a_tensor)?);
                
                self.accumulate_grad(a, &grad_a)?;
                self.accumulate_grad(b, &grad_b)?;
            }
            
            Operation::Div { a, b } => {
                let a_tensor = self.get_tensor(a).unwrap();
                let b_tensor = self.get_tensor(b).unwrap();
                
                let grad_a = Gradient::new(crate::tensor::ops::div(grad.data(), &b_tensor)?);
                let grad_b = Gradient::new(crate::tensor::ops::neg(&crate::tensor::ops::div(
                    &crate::tensor::ops::mul(grad.data(), &a_tensor)?,
                    &crate::tensor::ops::mul(&b_tensor, &b_tensor)?,
                )?));
                
                self.accumulate_grad(a, &grad_a)?;
                self.accumulate_grad(b, &grad_b)?;
            }
            
            Operation::MatMul { a, b } => {
                let a_tensor = self.get_tensor(a).unwrap();
                let b_tensor = self.get_tensor(b).unwrap();
                
                let grad_a = Gradient::new(crate::tensor::ops::matmul(
                    grad.data(),
                    &b_tensor.transpose()?,
                )?);
                let grad_b = Gradient::new(crate::tensor::ops::matmul(
                    &a_tensor.transpose()?,
                    grad.data(),
                )?);
                
                self.accumulate_grad(a, &grad_a)?;
                self.accumulate_grad(b, &grad_b)?;
            }
            
            Operation::ReLU { input } => {
                let input_tensor = self.get_tensor(input).unwrap();
                let grad_input = Gradient::new(crate::tensor::ops::relu_backward(
                    grad.data(),
                    &input_tensor,
                ));
                self.accumulate_grad(input, &grad_input)?;
            }
            
            Operation::Sigmoid { input } => {
                let output = self.get_tensor(node_id).unwrap();
                let grad_input = Gradient::new(crate::tensor::ops::sigmoid_backward(
                    grad.data(),
                    &output,
                ));
                self.accumulate_grad(input, &grad_input)?;
            }
            
            Operation::Tanh { input } => {
                let output = self.get_tensor(node_id).unwrap();
                let grad_input = Gradient::new(crate::tensor::ops::tanh_backward(
                    grad.data(),
                    &output,
                ));
                self.accumulate_grad(input, &grad_input)?;
            }
            
            Operation::Softmax { input, dim } => {
                let output = self.get_tensor(node_id).unwrap();
                let grad_input = Gradient::new(crate::tensor::ops::softmax_backward(
                    grad.data(),
                    &output,
                    dim,
                )?);
                self.accumulate_grad(input, &grad_input)?;
            }
            
            Operation::Sum { input, dim } => {
                let input_tensor = self.get_tensor(input).unwrap();
                let grad_input = if let Some(d) = dim {
                    Gradient::new(input_tensor.copy())
                } else {
                    grad
                };
                self.accumulate_grad(input, &grad_input)?;
            }
            
            Operation::Mean { input, dim } => {
                let input_tensor = self.get_tensor(input).unwrap();
                let n = if let Some(d) = dim {
                    input_tensor.shape()[d] as f32
                } else {
                    input_tensor.size() as f32
                };
                let grad_input = Gradient::new(crate::tensor::ops::div(grad.data(), n));
                self.accumulate_grad(input, &grad_input)?;
            }
            
            Operation::Exp { input } => {
                let output = self.get_tensor(node_id).unwrap();
                let grad_input = Gradient::new(crate::tensor::ops::mul(grad.data(), &output)?);
                self.accumulate_grad(input, &grad_input)?;
            }
            
            Operation::Log { input } => {
                let input_tensor = self.get_tensor(input).unwrap();
                let grad_input = Gradient::new(crate::tensor::ops::div(
                    grad.data(),
                    &input_tensor,
                )?);
                self.accumulate_grad(input, &grad_input)?;
            }
            
            Operation::Neg { input } => {
                let grad_input = Gradient::new(crate::tensor::ops::neg(grad.data()));
                self.accumulate_grad(input, &grad_input)?;
            }
            
            _ => {}
        }
        
        Ok(())
    }

    fn accumulate_grad(&self, node_id: NodeId, grad: &Gradient) -> Result<()> {
        let existing_grad = self.get_grad(node_id);
        match existing_grad {
            Some(mut existing) => {
                existing.accumulate(grad)?;
                self.set_grad(node_id, existing);
            }
            None => {
                self.set_grad(node_id, grad.clone());
            }
        }
        Ok(())
    }

    pub fn zero_grad(&self) {
        let mut nodes = self.nodes.write().unwrap();
        for node in nodes.values_mut() {
            node.grad = None;
        }
    }
}

impl Default for ComputationalGraph {
    fn default() -> Self {
        Self::new()
    }
}

pub struct Autograd {
    graph: ComputationalGraph,
}

impl Autograd {
    pub fn new() -> Self {
        Self {
            graph: ComputationalGraph::new(),
        }
    }

    pub fn graph(&self) -> &ComputationalGraph {
        &self.graph
    }

    pub fn graph_mut(&mut self) -> &mut ComputationalGraph {
        &mut self.graph
    }

    pub fn variable(&mut self, tensor: Tensor) -> NodeId {
        let mut t = tensor;
        t.set_requires_grad(true);
        self.graph.add_input(t)
    }

    pub fn constant(&mut self, tensor: Tensor) -> NodeId {
        self.graph.add_input(tensor)
    }

    pub fn add(&mut self, a: NodeId, b: NodeId) -> Result<NodeId> {
        let a_tensor = self.graph.get_tensor(a).ok_or_else(|| Error::Tensor("Node a not found".into()))?;
        let b_tensor = self.graph.get_tensor(b).ok_or_else(|| Error::Tensor("Node b not found".into()))?;
        let result = crate::tensor::ops::add(&a_tensor, &b_tensor)?;
        Ok(self.graph.add_node(result, Operation::Add { a, b }))
    }

    pub fn sub(&mut self, a: NodeId, b: NodeId) -> Result<NodeId> {
        let a_tensor = self.graph.get_tensor(a).ok_or_else(|| Error::Tensor("Node a not found".into()))?;
        let b_tensor = self.graph.get_tensor(b).ok_or_else(|| Error::Tensor("Node b not found".into()))?;
        let result = crate::tensor::ops::sub(&a_tensor, &b_tensor)?;
        Ok(self.graph.add_node(result, Operation::Sub { a, b }))
    }

    pub fn mul(&mut self, a: NodeId, b: NodeId) -> Result<NodeId> {
        let a_tensor = self.graph.get_tensor(a).ok_or_else(|| Error::Tensor("Node a not found".into()))?;
        let b_tensor = self.graph.get_tensor(b).ok_or_else(|| Error::Tensor("Node b not found".into()))?;
        let result = crate::tensor::ops::mul(&a_tensor, &b_tensor)?;
        Ok(self.graph.add_node(result, Operation::Mul { a, b }))
    }

    pub fn matmul(&mut self, a: NodeId, b: NodeId) -> Result<NodeId> {
        let a_tensor = self.graph.get_tensor(a).ok_or_else(|| Error::Tensor("Node a not found".into()))?;
        let b_tensor = self.graph.get_tensor(b).ok_or_else(|| Error::Tensor("Node b not found".into()))?;
        let result = crate::tensor::ops::matmul(&a_tensor, &b_tensor)?;
        Ok(self.graph.add_node(result, Operation::MatMul { a, b }))
    }

    pub fn relu(&mut self, input: NodeId) -> Result<NodeId> {
        let input_tensor = self.graph.get_tensor(input).ok_or_else(|| Error::Tensor("Input node not found".into()))?;
        let result = crate::tensor::ops::relu(&input_tensor);
        Ok(self.graph.add_node(result, Operation::ReLU { input }))
    }

    pub fn sigmoid(&mut self, input: NodeId) -> Result<NodeId> {
        let input_tensor = self.graph.get_tensor(input).ok_or_else(|| Error::Tensor("Input node not found".into()))?;
        let result = crate::tensor::ops::sigmoid(&input_tensor);
        Ok(self.graph.add_node(result, Operation::Sigmoid { input }))
    }

    pub fn tanh(&mut self, input: NodeId) -> Result<NodeId> {
        let input_tensor = self.graph.get_tensor(input).ok_or_else(|| Error::Tensor("Input node not found".into()))?;
        let result = crate::tensor::ops::tanh(&input_tensor);
        Ok(self.graph.add_node(result, Operation::Tanh { input }))
    }

    pub fn softmax(&mut self, input: NodeId, dim: usize) -> Result<NodeId> {
        let input_tensor = self.graph.get_tensor(input).ok_or_else(|| Error::Tensor("Input node not found".into()))?;
        let result = crate::tensor::ops::softmax(&input_tensor, dim)?;
        Ok(self.graph.add_node(result, Operation::Softmax { input, dim }))
    }

    pub fn mean(&mut self, input: NodeId, dim: Option<usize>) -> Result<NodeId> {
        let input_tensor = self.graph.get_tensor(input).ok_or_else(|| Error::Tensor("Input node not found".into()))?;
        let result = crate::tensor::ops::mean(&input_tensor, dim)?;
        Ok(self.graph.add_node(result, Operation::Mean { input, dim }))
    }

    pub fn backward(&self, loss_node: NodeId) -> Result<()> {
        self.graph.backward(loss_node)
    }

    pub fn get_tensor(&self, node_id: NodeId) -> Option<Tensor> {
        self.graph.get_tensor(node_id)
    }

    pub fn get_grad(&self, node_id: NodeId) -> Option<Tensor> {
        self.graph.get_grad(node_id).map(|g| g.data().clone())
    }

    pub fn zero_grad(&self) {
        self.graph.zero_grad();
    }
}

impl Default for Autograd {
    fn default() -> Self {
        Self::new()
    }
}

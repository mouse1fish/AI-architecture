use crate::config::SchedulerConfig;
use crate::error::{Error, Result};
use crate::thought::{ThoughtType, ThoughtUnit};
use crossbeam::channel::{self, Receiver, Sender};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use tokio::sync::RwLock;
use uuid::Uuid;

pub type TaskId = Uuid;

#[derive(Debug, Clone)]
pub struct Task {
    pub id: TaskId,
    pub thought_id: Uuid,
    pub task_type: TaskType,
    pub priority: f32,
    pub status: TaskStatus,
    pub dependencies: Vec<TaskId>,
    pub result: Option<TaskResult>,
}

#[derive(Debug, Clone)]
pub enum TaskType {
    EncodeText { text: String },
    EncodeImage { pixels: Vec<u8>, width: usize, height: usize },
    EncodeASVG { asvg_id: Uuid },
    EncodeLS3D { scene_id: Uuid },
    RetrieveMemory { query: Vec<f32>, top_k: usize },
    StoreMemory { thought_id: Uuid },
    GenerateText { prompt: String, max_tokens: usize },
    Generate3D { description: String },
    ProcessInput { input: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskStatus {
    Pending,
    Running,
    Completed,
    Failed,
}

#[derive(Debug, Clone)]
pub enum TaskResult {
    Vector(Vec<f32>),
    Text(String),
    MemoryIds(Vec<Uuid>),
    Success(bool),
}

pub struct TaskQueue {
    pending: VecDeque<Task>,
    running: HashMap<TaskId, Task>,
    completed: HashMap<TaskId, Task>,
    config: SchedulerConfig,
}

impl TaskQueue {
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            pending: VecDeque::new(),
            running: HashMap::new(),
            completed: HashMap::new(),
            config,
        }
    }

    pub fn push(&mut self, task: Task) {
        self.pending.push_back(task);
        self.sort_by_priority();
    }

    pub fn push_front(&mut self, task: Task) {
        self.pending.push_front(task);
    }

    fn sort_by_priority(&mut self) {
        let mut tasks: Vec<Task> = self.pending.drain(..).collect();
        tasks.sort_by(|a, b| b.priority.partial_cmp(&a.priority).unwrap_or(std::cmp::Ordering::Equal));
        self.pending = tasks.into_iter().collect();
    }

    pub fn pop(&mut self) -> Option<Task> {
        loop {
            let task = self.pending.pop_front()?;
            
            if self.dependencies_satisfied(&task) {
                self.running.insert(task.id, task.clone());
                return Some(task);
            } else {
                self.pending.push_back(task);
                if self.all_blocked() {
                    return None;
                }
            }
        }
    }

    fn dependencies_satisfied(&self, task: &Task) -> bool {
        task.dependencies
            .iter()
            .all(|dep_id| self.completed.contains_key(dep_id))
    }

    fn all_blocked(&self) -> bool {
        self.pending.iter().all(|t| !self.dependencies_satisfied(t))
    }

    pub fn complete(&mut self, task_id: TaskId, result: TaskResult) -> Result<()> {
        if let Some(mut task) = self.running.remove(&task_id) {
            task.status = TaskStatus::Completed;
            task.result = Some(result);
            self.completed.insert(task_id, task);
            Ok(())
        } else {
            Err(Error::Scheduling(format!("Task {} not found in running queue", task_id)))
        }
    }

    pub fn fail(&mut self, task_id: TaskId, error: String) -> Result<()> {
        if let Some(mut task) = self.running.remove(&task_id) {
            task.status = TaskStatus::Failed;
            self.completed.insert(task_id, task);
            Err(Error::Scheduling(error))
        } else {
            Err(Error::Scheduling(format!("Task {} not found in running queue", task_id)))
        }
    }

    pub fn len(&self) -> usize {
        self.pending.len() + self.running.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pending.is_empty() && self.running.is_empty()
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    pub fn running_count(&self) -> usize {
        self.running.len()
    }

    pub fn get_result(&self, task_id: TaskId) -> Option<&TaskResult> {
        self.completed.get(&task_id).and_then(|t| t.result.as_ref())
    }
}

pub struct ParallelScheduler {
    config: SchedulerConfig,
    task_queue: Arc<RwLock<TaskQueue>>,
    workers: Vec<JoinHandle<()>>,
    task_sender: Sender<Task>,
    result_receiver: Receiver<(TaskId, Result<TaskResult>)>,
    shutdown: Arc<RwLock<bool>>,
}

impl ParallelScheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        let (task_sender, task_receiver) = channel::bounded(config.queue_capacity);
        let (result_sender, result_receiver) = channel::bounded(config.queue_capacity);
        
        let task_queue = Arc::new(RwLock::new(TaskQueue::new(config.clone())));
        let shutdown = Arc::new(RwLock::new(false));
        
        let workers: Vec<JoinHandle<()>> = (0..config.max_parallel_tasks)
            .map(|worker_id| {
                let task_receiver = task_receiver.clone();
                let result_sender = result_sender.clone();
                let shutdown_clone = shutdown.clone();
                
                thread::spawn(move || {
                    loop {
                        if *shutdown_clone.blocking_read() {
                            break;
                        }
                        
                        match task_receiver.recv_timeout(std::time::Duration::from_millis(100)) {
                            Ok(task) => {
                                let result = Self::execute_task(&task);
                                let _ = result_sender.send((task.id, result));
                            }
                            Err(_) => continue,
                        }
                    }
                })
            })
            .collect();
        
        Self {
            config,
            task_queue,
            workers,
            task_sender,
            result_receiver,
            shutdown,
        }
    }

    fn execute_task(task: &Task) -> Result<TaskResult> {
        match &task.task_type {
            TaskType::EncodeText { text } => {
                Ok(TaskResult::Vector(vec![0.0; 768]))
            }
            TaskType::EncodeImage { pixels, width, height } => {
                Ok(TaskResult::Vector(vec![0.0; 768]))
            }
            TaskType::RetrieveMemory { query, top_k } => {
                Ok(TaskResult::MemoryIds(vec![]))
            }
            TaskType::StoreMemory { thought_id } => {
                Ok(TaskResult::Success(true))
            }
            TaskType::GenerateText { prompt, max_tokens } => {
                Ok(TaskResult::Text(format!("Generated response for: {}", prompt)))
            }
            TaskType::Generate3D { description } => {
                Ok(TaskResult::Success(true))
            }
            TaskType::ProcessInput { input } => {
                Ok(TaskResult::Text(format!("Processed: {}", input)))
            }
            _ => Ok(TaskResult::Success(true)),
        }
    }

    pub async fn submit(&self, task: Task) -> Result<()> {
        let mut queue = self.task_queue.write().await;
        queue.push(task.clone());
        
        if queue.running_count() < self.config.max_parallel_tasks {
            if let Some(runnable) = queue.pop() {
                self.task_sender.send(runnable).map_err(|e| {
                    Error::Scheduling(format!("Failed to send task: {}", e))
                })?;
            }
        }
        
        Ok(())
    }

    pub async fn submit_batch(&self, tasks: Vec<Task>) -> Result<()> {
        for task in tasks {
            self.submit(task).await?;
        }
        Ok(())
    }

    pub async fn collect_results(&self) -> Vec<(TaskId, Result<TaskResult>)> {
        let mut results = Vec::new();
        
        while let Ok((task_id, result)) = self.result_receiver.try_recv() {
            results.push((task_id, result));
        }
        
        results
    }

    pub async fn wait_for_completion(&self, task_id: TaskId) -> Result<TaskResult> {
        loop {
            {
                let queue = self.task_queue.read().await;
                if let Some(result) = queue.get_result(task_id) {
                    return Ok(result.clone());
                }
            }
            
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    }

    pub async fn shutdown(&self) {
        {
            let mut shutdown = self.shutdown.write().await;
            *shutdown = true;
        }
    }

    pub async fn status(&self) -> SchedulerStatus {
        let queue = self.task_queue.read().await;
        SchedulerStatus {
            pending_tasks: queue.pending_count(),
            running_tasks: queue.running_count(),
            completed_tasks: queue.completed.len(),
            max_workers: self.config.max_parallel_tasks,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SchedulerStatus {
    pub pending_tasks: usize,
    pub running_tasks: usize,
    pub completed_tasks: usize,
    pub max_workers: usize,
}

impl Task {
    pub fn new(task_type: TaskType, thought_id: Uuid, priority: f32) -> Self {
        Self {
            id: Uuid::new_v4(),
            thought_id,
            task_type,
            priority,
            status: TaskStatus::Pending,
            dependencies: Vec::new(),
            result: None,
        }
    }

    pub fn with_dependencies(mut self, deps: Vec<TaskId>) -> Self {
        self.dependencies = deps;
        self
    }

    pub fn high_priority(task_type: TaskType, thought_id: Uuid) -> Self {
        Self::new(task_type, thought_id, 1.0)
    }

    pub fn normal_priority(task_type: TaskType, thought_id: Uuid) -> Self {
        Self::new(task_type, thought_id, 0.5)
    }

    pub fn low_priority(task_type: TaskType, thought_id: Uuid) -> Self {
        Self::new(task_type, thought_id, 0.2)
    }
}

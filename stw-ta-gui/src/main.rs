use axum::{
    extract::{Multipart, State},
    http::StatusCode,
    response::{Html, IntoResponse, Json},
    routing::{get, post},
    Router,
};
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
use std::sync::Arc;
use stw_ta_core::{Config, MainThought, UserInput};
use tokio::sync::RwLock;

struct AppState {
    main_thought: Arc<RwLock<MainThought>>,
}

#[derive(Debug, Serialize, Deserialize)]
struct ChatRequest {
    message: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct ChatResponse {
    response: String,
    thought_id: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct StatsResponse {
    total_memory_entries: usize,
    total_thoughts: usize,
    pending_tasks: usize,
    running_tasks: usize,
}

#[derive(Debug, Serialize, Deserialize)]
struct Generate3DRequest {
    description: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct Generate3DResponse {
    scene_id: String,
    primitives: Vec<PrimitiveInfo>,
}

#[derive(Debug, Serialize, Deserialize)]
struct PrimitiveInfo {
    id: u32,
    label: String,
    primitive_type: String,
    position: [f32; 3],
    scale: [f32; 3],
    color: [u8; 3],
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();
    
    println!("========================================");
    println!("STW-TA GUI Server");
    println!("========================================\n");
    
    let config = Config::default();
    let main_thought = MainThought::new(config);
    main_thought.initialize().await?;
    
    let state = Arc::new(AppState {
        main_thought: Arc::new(RwLock::new(main_thought)),
    });
    
    let app = Router::new()
        .route("/", get(index))
        .route("/api/chat", post(chat))
        .route("/api/stats", get(stats))
        .route("/api/generate3d", post(generate_3d))
        .route("/api/image", post(process_image))
        .with_state(state);
    
    let addr = SocketAddr::from(([127, 0, 0, 1], 3000));
    println!("Server running at http://{}", addr);
    println!("Open this URL in your browser to use the STW-TA GUI\n");
    
    axum::Server::bind(&addr)
        .serve(app.into_make_service())
        .await?;
    
    Ok(())
}

async fn index() -> Html<&'static str> {
    Html(include_str!("../static/index.html"))
}

async fn chat(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatRequest>,
) -> Result<Json<ChatResponse>, StatusCode> {
    let result = state
        .main_thought
        .read()
        .await
        .process_input(UserInput::text(&req.message))
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    
    Ok(Json(ChatResponse {
        response: result.response,
        thought_id: result.thought_id.to_string(),
    }))
}

async fn stats(State(state): State<Arc<AppState>>) -> Result<Json<StatsResponse>, StatusCode> {
    let stats = state.main_thought.read().await.get_stats().await;
    
    Ok(Json(StatsResponse {
        total_memory_entries: stats.memory.total_entries,
        total_thoughts: stats.thoughts.total_count,
        pending_tasks: stats.scheduler.pending_tasks,
        running_tasks: stats.scheduler.running_tasks,
    }))
}

async fn generate_3d(
    State(state): State<Arc<AppState>>,
    Json(req): Json<Generate3DRequest>,
) -> Result<Json<Generate3DResponse>, StatusCode> {
    let scene = state
        .main_thought
        .read()
        .await
        .generate_3d_from_text(&req.description)
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    
    let primitives = scene
        .primitives
        .iter()
        .map(|p| PrimitiveInfo {
            id: p.id,
            label: p.label.clone(),
            primitive_type: p.primitive_type.as_str().to_string(),
            position: p.transform.position,
            scale: p.transform.scale,
            color: [p.color.r, p.color.g, p.color.b],
        })
        .collect();
    
    Ok(Json(Generate3DResponse {
        scene_id: scene.metadata.id.to_string(),
        primitives,
    }))
}

async fn process_image(
    State(state): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> Result<Json<Generate3DResponse>, StatusCode> {
    while let Some(field) = multipart.next_field().await.unwrap_or(None) {
        let data = field.bytes().await.unwrap_or_default();
        
        if !data.is_empty() {
            let pixels = data.to_vec();
            
            let scene = state
                .main_thought
                .read()
                .await
                .process_image_to_3d(&pixels, 256, 256)
                .await
                .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
            
            let primitives = scene
                .primitives
                .iter()
                .map(|p| PrimitiveInfo {
                    id: p.id,
                    label: p.label.clone(),
                    primitive_type: p.primitive_type.as_str().to_string(),
                    position: p.transform.position,
                    scale: p.transform.scale,
                    color: [p.color.r, p.color.g, p.color.b],
                })
                .collect();
            
            return Ok(Json(Generate3DResponse {
                scene_id: scene.metadata.id.to_string(),
                primitives,
            }));
        }
    }
    
    Err(StatusCode::BAD_REQUEST)
}

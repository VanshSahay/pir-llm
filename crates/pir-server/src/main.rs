use axum::{extract::State, routing::post, Json, Router};
use pir_core::field::FieldElement;
use pir_hf_loader::load_embedding_table;
use std::path::PathBuf;
use std::sync::Arc;
use tracing::info;

mod shard;
use shard::EmbeddingShard;

/// Shared application state: the loaded embedding shard and its metadata.
#[derive(Clone)]
struct AppState {
    shard: Arc<EmbeddingShard>,
    scale: f32,
}

/// Request body: a PIR query vector.
#[derive(serde::Deserialize)]
struct QueryRequest {
    query: Vec<u32>,
}

/// Response body: the answer vector (one field element per embedding dimension).
#[derive(serde::Serialize)]
struct AnswerResponse {
    answer: Vec<u32>,
}

#[derive(serde::Deserialize)]
struct NeighborsRequest {
    embedding: Vec<f32>,
    k: usize,
}

#[derive(serde::Serialize)]
struct NeighborInfo {
    token_id: usize,
    score: f32,
}

#[derive(serde::Serialize)]
struct NeighborsResponse {
    neighbors: Vec<NeighborInfo>,
}

/// POST /neighbors — find top-k similar tokens by dot product.
async fn handle_neighbors(
    State(state): State<AppState>,
    Json(req): Json<NeighborsRequest>,
) -> Json<NeighborsResponse> {
    let results = state.shard.find_neighbors(&req.embedding, req.k);
    Json(NeighborsResponse {
        neighbors: results
            .into_iter()
            .map(|(token_id, score)| NeighborInfo { token_id, score })
            .collect(),
    })
}

/// POST /answer — compute dot_product(query, embedding_table) mod M31.
async fn handle_answer(
    State(state): State<AppState>,
    Json(req): Json<QueryRequest>,
) -> Json<AnswerResponse> {
    let query: Vec<FieldElement> = req.query.iter().map(|&v| FieldElement::new(v)).collect();

    let result = state.shard.dot_product_mod_p(&query);

    Json(AnswerResponse {
        answer: result.iter().map(|e| e.value()).collect(),
    })
}

/// GET /health — readiness check.
async fn handle_health(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "status": "ok",
        "vocab_size": state.shard.vocab_size(),
        "d_model": state.shard.d_model(),
        "scale": state.scale,
    }))
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt::init();

    // Parse args
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: pir-replica <model_path.safetensors> <port>");
        std::process::exit(1);
    }
    let model_path = PathBuf::from(&args[1]);
    let port: u16 = args[2].parse().expect("invalid port number");

    info!("Loading embedding table from {:?}", model_path);
    let table = load_embedding_table(&model_path)
        .unwrap_or_else(|e| panic!("failed to load model: {}", e));

    info!(
        "Loaded embedding table: vocab_size={}, d_model={}, scale={:.6}",
        table.vocab_size, table.d_model, table.scale
    );

    let shard = Arc::new(EmbeddingShard::new(
        table.vocab_size,
        table.d_model,
        table.data.clone(),
    ));

    let state = AppState {
        shard,
        scale: table.scale,
    };

    let app = Router::new()
        .route("/answer", post(handle_answer))
        .route("/neighbors", post(handle_neighbors))
        .route("/health", axum::routing::get(handle_health))
        .with_state(state);

    let addr = format!("127.0.0.1:{}", port);
    info!("pir-replica listening on {}", addr);

    let listener = tokio::net::TcpListener::bind(&addr).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}

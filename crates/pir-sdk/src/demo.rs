//! Web demo server for PIR-LLM.
//!
//! Serves the UI and implements the PIR client protocol natively in Rust.
//! Talks to Rust replicas via HTTP, tokenizes input text, generates PIR
//! queries, decodes answers, and visualizes results.

use axum::{
    extract::State,
    response::Json as JsonResp,
    routing::{get, post},
    Router,
};
use pir_core::field::{FieldElement, M31};
use pir_transport::{fan_out_queries, ReplicaClient, TransportConfig};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::Mutex as TokioMutex;
use tracing::info;

// ── App state ──────────────────────────────────────────────────────

struct DemoState {
    vocab_size: usize,
    d_model: usize,
    scale: f32,
    replica_urls: Vec<String>,
    clients: Vec<ReplicaClient>,
    transport_config: TransportConfig,
    /// Token ID → token string (reverse lookup)
    id_to_word: HashMap<u32, String>,
    /// Sorted vocab entries by descending length for greedy tokenization
    vocab_sorted: Vec<(String, u32)>,
    query_history: TokioMutex<Vec<HistoryEntry>>,
}

#[derive(Debug, Clone, Serialize)]
struct HistoryEntry {
    text: String,
    token_ids: Vec<u32>,
    token_words: Vec<String>,
    embedding_preview: Vec<f32>,
    full_embedding: Vec<f32>,
    time_ms: f64,
}

// ── Field helpers ──────────────────────────────────────────────────

fn add_m31(a: u32, b: u32) -> u32 {
    reduce_m31(a as u64 + b as u64)
}

fn sub_m31(a: u32, b: u32) -> u32 {
    reduce_m31(a as u64 + M31 as u64 - b as u64)
}

fn reduce_m31(x: u64) -> u32 {
    let lo = (x & M31 as u64) as u32;
    let hi = (x >> 31) as u32;
    let reduced = lo.wrapping_add(hi);
    if reduced >= M31 {
        reduced - M31
    } else {
        reduced
    }
}

/// Generate PIR query vectors for token `theta`.
fn generate_queries(theta: usize, vocab_size: usize, n_replicas: usize) -> Vec<Vec<u32>> {
    let mut rng = rand::thread_rng();
    let mut queries: Vec<Vec<u32>> = (0..n_replicas - 1)
        .map(|_| (0..vocab_size).map(|_| rng.gen::<u32>() & M31).collect())
        .collect();

    // Last query = e_theta - sum of previous
    let mut last = vec![0u32; vocab_size];
    last[theta] = 1;
    for q in &queries {
        for i in 0..vocab_size {
            last[i] = sub_m31(last[i], q[i]);
        }
    }
    queries.push(last);
    queries
}

/// Convert field element back to i16 (for dequantization).
fn field_to_i16(v: u32) -> i16 {
    if v > M31 / 2 {
        -((M31 - v) as i32) as i16
    } else {
        v as i16
    }
}

// ── Tokenizer ──────────────────────────────────────────────────────

/// Load vocab from a tokenizer.json file.
fn load_tokenizer_vocab(path: &std::path::Path) -> (HashMap<String, u32>, HashMap<u32, String>) {
    let data = std::fs::read_to_string(path).unwrap_or_default();
    let json: serde_json::Value = serde_json::from_str(&data).unwrap_or_default();

    let mut word_to_id = HashMap::new();
    let mut id_to_word = HashMap::new();

    // Main vocab
    if let Some(vocab) = json["model"]["vocab"].as_object() {
        for (word, id) in vocab {
            if let Some(id) = id.as_u64() {
                let id = id as u32;
                word_to_id.insert(word.clone(), id);
                id_to_word.insert(id, word.clone());
            }
        }
    }

    // Added tokens
    if let Some(added) = json["added_tokens"].as_array() {
        for entry in added {
            if let (Some(id), Some(content)) =
                (entry["id"].as_u64(), entry["content"].as_str())
            {
                let id = id as u32;
                word_to_id.insert(content.to_string(), id);
                id_to_word.insert(id, content.to_string());
            }
        }
    }

    (word_to_id, id_to_word)
}

/// Simple greedy longest-match tokenizer.
/// For a proper BPE tokenizer, use the `tokenizers` crate.
/// This works well enough for demo purposes (handles most English words).
fn tokenize(text: &str, vocab: &[(String, u32)]) -> Vec<u32> {
    // Prepend the BPE space prefix (used by Llama/Qwen/Phi tokenizers)
    let text = format!("▁{}", text.trim());
    if text.is_empty() {
        return vec![];
    }

    let mut ids = Vec::new();
    let mut pos = 0;

    while pos < text.len() {
        let remaining = &text[pos..];
        let mut best_len = 0;
        let mut best_id = 0u32;

        // Try each vocab entry to find longest match at current position
        for (token_str, tid) in vocab {
            if remaining.starts_with(token_str.as_str()) && token_str.len() > best_len {
                best_len = token_str.len();
                best_id = *tid;
            }
        }

        if best_len > 0 {
            ids.push(best_id);
            pos += best_len;
        } else {
            // No full match — advance by one char and try to match it
            let ch = remaining.chars().next().unwrap();
            let ch_str = ch.to_string();
            if let Some(tid) = vocab.iter().find(|(t, _)| t == &ch_str).map(|(_, id)| *id) {
                ids.push(tid);
            }
            pos += ch.len_utf8();
        }
    }

    ids
}

// ── Cosine similarity ─────────────────────────────────────────────

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na < 1e-10 || nb < 1e-10 {
        0.0
    } else {
        dot / (na * nb)
    }
}

// ── API types ──────────────────────────────────────────────────────

#[derive(Deserialize)]
struct QueryRequest {
    text: String,
    replicas: Option<String>,
}

#[derive(Serialize)]
struct QueryResult {
    token_id: u32,
    word: String,
    embedding: Vec<f32>,
    time_ms: f64,
}

#[derive(Serialize)]
struct QueryVizData {
    replica: usize,
    sample: Vec<u32>,
    min: u32,
    max: u32,
    mean: f64,
    std: f64,
    label: String,
}

#[derive(Debug, Clone, Serialize)]
struct NeighborInfo {
    token_id: usize,
    word: String,
    score: f32,
}

#[derive(Serialize)]
struct QueryResponse {
    results: Vec<QueryResult>,
    total_time_ms: f64,
    vocab_size: usize,
    d_model: usize,
    n_replicas: usize,
    query_vectors: Option<Vec<QueryVizData>>,
    queried_token: Option<u32>,
    sim_words: Vec<String>,
    sim_matrix: Vec<Vec<f32>>,
    history: Vec<HistorySummary>,
    neighbors: Vec<NeighborInfo>,
    response_text: String,
}

#[derive(Serialize)]
struct HistorySummary {
    text: String,
    tokens: usize,
    time_ms: f64,
}

#[derive(Serialize)]
struct StatsResponse {
    vocab_size: usize,
    d_model: usize,
    scale: f32,
    replicas: Vec<String>,
    model_path: Option<String>,
    queries_served: usize,
}

// ── Handlers ───────────────────────────────────────────────────────

async fn handle_query(
    State(state): State<Arc<DemoState>>,
    JsonResp(req): JsonResp<QueryRequest>,
) -> JsonResp<QueryResponse> {
    let total_start = std::time::Instant::now();

    let replica_urls = req
        .replicas
        .as_ref()
        .map(|r| {
            r.split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
        })
        .unwrap_or_else(|| state.replica_urls.clone());

    let n_replicas = replica_urls.len();

    // Tokenize
    let token_ids = tokenize(&req.text, &state.vocab_sorted);

    let mut results = Vec::new();
    let mut last_queries: Option<Vec<Vec<u32>>> = None;
    let mut last_theta: Option<u32> = None;

    for &token_id in &token_ids {
        let t_start = std::time::Instant::now();

        // Generate PIR queries
        let queries = generate_queries(token_id as usize, state.vocab_size, n_replicas);

        // Convert queries to FieldElement for transport
        let fe_queries: Vec<Vec<FieldElement>> = queries
            .iter()
            .map(|q| q.iter().map(|&v| FieldElement::new(v)).collect())
            .collect();

        // Fan out to replicas
        let raw_answers = fan_out_queries(&state.clients, &fe_queries, &state.transport_config)
            .await
            .unwrap_or_else(|e| {
                tracing::error!("Query failed: {e}");
                vec![vec![FieldElement::ZERO; state.d_model]; n_replicas]
            });

        // Decode: sum all answers
        let mut decoded = vec![0u32; state.d_model];
        for ans in &raw_answers {
            for d in 0..state.d_model {
                decoded[d] = add_m31(decoded[d], ans[d].value());
            }
        }

        // Convert to f32
        let embedding: Vec<f32> = decoded
            .iter()
            .map(|&v| field_to_i16(v) as f32 * state.scale)
            .collect();

        let elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let word = state
            .id_to_word
            .get(&token_id)
            .cloned()
            .unwrap_or_else(|| format!("<{}>", token_id));

        results.push(QueryResult {
            token_id,
            word,
            embedding,
            time_ms: elapsed_ms,
        });

        last_queries = Some(queries);
        last_theta = Some(token_id);
    }

    let total_elapsed = total_start.elapsed().as_secs_f64() * 1000.0;

    // Save to history
    if !results.is_empty() {
        let preview = results[0].embedding.clone();
        let full = results[0].embedding.clone();
        let mut history = state.query_history.lock().await;
        history.insert(
            0,
            HistoryEntry {
                text: req.text.clone(),
                token_ids: token_ids.clone(),
                token_words: results.iter().map(|r| r.word.clone()).collect(),
                embedding_preview: preview,
                full_embedding: full,
                time_ms: total_elapsed,
            },
        );
        if history.len() > 50 {
            history.truncate(50);
        }
    }

    // Look up nearest neighbors to build a "response" (simulates LLM output)
    let queried_ids: Vec<u32> = results.iter().map(|r| r.token_id).collect();
    let (neighbors, response_text) = if let Some(first_result) = results.first() {
        match state.clients[0].find_neighbors(&first_result.embedding, 20).await {
            Ok(raw_neighbors) => {
                let neighbor_infos: Vec<NeighborInfo> = raw_neighbors
                    .into_iter()
                    .filter(|(tid, _)| !queried_ids.contains(&(*tid as u32)))
                    .filter_map(|(tid, score)| {
                        let raw_word = state
                            .id_to_word
                            .get(&(tid as u32))
                            .cloned()
                            .unwrap_or_else(|| format!("<{}>", tid));
                        // Strip BPE prefix and skip empty/punctuation-only tokens
                        let clean = raw_word.trim_start_matches('▁').trim_start_matches('Ġ');
                        if clean.is_empty() || clean.len() > 30 {
                            return None;
                        }
                        Some(NeighborInfo {
                            token_id: tid,
                            word: clean.to_string(),
                            score,
                        })
                    })
                    .collect();
                let text = neighbor_infos
                    .iter()
                    .take(6)
                    .map(|n| n.word.as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                (neighbor_infos, text)
            }
            Err(e) => {
                tracing::warn!("Neighbor lookup failed: {e}");
                (Vec::new(), String::new())
            }
        }
    } else {
        (Vec::new(), String::new())
    };

    // Build similarity matrix from history
    let history = state.query_history.lock().await;
    let mut all_words: Vec<String> = Vec::new();
    let mut all_embeddings: Vec<Vec<f32>> = Vec::new();

    for entry in history.iter() {
        let word = entry.token_words.join("+");
        if !all_words.contains(&word) {
            all_words.push(word);
            all_embeddings.push(entry.full_embedding.clone());
        }
    }

    // Compute pairwise similarities
    let n = all_words.len();
    let mut sim_matrix = vec![vec![0.0f32; n]; n];
    for i in 0..n {
        sim_matrix[i][i] = 1.0;
        for j in (i + 1)..n {
            let sim = cosine_similarity(&all_embeddings[i], &all_embeddings[j]);
            sim_matrix[i][j] = sim;
            sim_matrix[j][i] = sim;
        }
    }

    // Build query vector visualization data
    let viz_queries = last_queries.map(|queries| {
        queries
            .into_iter()
            .enumerate()
            .map(|(qi, qvec)| {
                let n_show = qvec.len().min(200);
                let sample = qvec[..n_show].to_vec();
                let min = *qvec.iter().min().unwrap_or(&0);
                let max = *qvec.iter().max().unwrap_or(&0);
                let mean = qvec.iter().map(|&x| x as f64).sum::<f64>() / qvec.len() as f64 / M31 as f64;
                let variance = qvec
                    .iter()
                    .map(|&x| {
                        let d = x as f64 - mean * M31 as f64;
                        d * d
                    })
                    .sum::<f64>()
                    / qvec.len() as f64;
                let std = variance.sqrt() / M31 as f64;
                let label = if qi < n_replicas - 1 {
                    format!("Replica {} (random)", qi + 1)
                } else {
                    format!("Replica {} (key)", qi + 1)
                };
                QueryVizData {
                    replica: qi,
                    sample,
                    min,
                    max,
                    mean,
                    std,
                    label,
                }
            })
            .collect()
    });

    let history_summary: Vec<HistorySummary> = history
        .iter()
        .take(20)
        .map(|h| HistorySummary {
            text: h.text.clone(),
            tokens: h.token_ids.len(),
            time_ms: h.time_ms,
        })
        .collect();

    JsonResp(QueryResponse {
        results,
        total_time_ms: total_elapsed,
        vocab_size: state.vocab_size,
        d_model: state.d_model,
        n_replicas,
        query_vectors: viz_queries,
        queried_token: last_theta,
        sim_words: all_words,
        sim_matrix,
        history: history_summary,
        neighbors,
        response_text,
    })
}

async fn handle_stats(State(state): State<Arc<DemoState>>) -> JsonResp<StatsResponse> {
    let history = state.query_history.lock().await;
    JsonResp(StatsResponse {
        vocab_size: state.vocab_size,
        d_model: state.d_model,
        scale: state.scale,
        replicas: state.replica_urls.clone(),
        model_path: None,
        queries_served: history.len(),
    })
}

// ── Server entry point ─────────────────────────────────────────────

pub async fn run_demo_server(
    model_path: &std::path::Path,
    replica_urls: Vec<String>,
    port: u16,
) -> Result<(), Box<dyn std::error::Error>> {
    // Load embedding metadata from a replica
    let transport_config = TransportConfig::default();
    let clients: Vec<ReplicaClient> = replica_urls
        .iter()
        .map(|url| ReplicaClient::new(url.clone()))
        .collect();

    let mut vocab_size = 0;
    let mut d_model = 0;
    let mut scale = 1.0f32;

    for client in &clients {
        match client.health_check().await {
            Ok(h) => {
                vocab_size = h.vocab_size;
                d_model = h.d_model;
                scale = h.scale;
                info!("Replica {}: vocab={}, d_model={}", client.base_url(), vocab_size, d_model);
                break;
            }
            Err(e) => {
                tracing::warn!("Replica {} not reachable: {}", client.base_url(), e);
            }
        }
    }

    if vocab_size == 0 {
        return Err("No replicas reachable".into());
    }

    // Load tokenizer vocab
    let tok_path = model_path.join("tokenizer.json");
    let (vocab, id_to_word) = if tok_path.exists() {
        info!("Loading tokenizer from {}", tok_path.display());
        load_tokenizer_vocab(&tok_path)
    } else {
        (HashMap::new(), HashMap::new())
    };
    info!("Loaded {} token entries", vocab.len());

    // Sort vocab by descending length for greedy tokenization
    let mut vocab_sorted: Vec<(String, u32)> = vocab.into_iter().collect();
    vocab_sorted.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

    let state = Arc::new(DemoState {
        vocab_size,
        d_model,
        scale,
        replica_urls,
        clients,
        transport_config,
        id_to_word,
        vocab_sorted,
        query_history: TokioMutex::new(Vec::new()),
    });

    // Build router
    let app = Router::new()
        .route("/api/query", post(handle_query))
        .route("/api/stats", get(handle_stats))
        .route("/", get(serve_index))
        .with_state(state);

    let addr = format!("0.0.0.0:{}", port);
    info!("PIR-LLM Demo UI → http://localhost:{}", port);

    let listener = tokio::net::TcpListener::bind(&addr).await?;
    axum::serve(listener, app).await?;

    Ok(())
}

/// Serve the embedded HTML UI.
async fn serve_index() -> axum::response::Html<&'static str> {
    axum::response::Html(include_str!("../../../demo/static/index.html"))
}

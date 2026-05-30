use pir_core::field::FieldElement;
use serde::{Deserialize, Serialize};
use std::time::Duration;
use tokio::task::JoinSet;
use tracing::{debug, error, info_span, Instrument};

/// A client for communicating with a single PIR replica.
#[derive(Debug, Clone)]
pub struct ReplicaClient {
    base_url: String,
    http_client: reqwest::Client,
}

/// Configuration for the transport layer.
#[derive(Debug, Clone)]
pub struct TransportConfig {
    /// Timeout for each individual replica request.
    pub replica_timeout: Duration,
    /// Maximum number of retries for transient failures.
    pub max_retries: u32,
    /// Base delay for exponential backoff.
    pub retry_base_delay: Duration,
}

impl Default for TransportConfig {
    fn default() -> Self {
        TransportConfig {
            replica_timeout: Duration::from_millis(500),
            max_retries: 3,
            retry_base_delay: Duration::from_millis(50),
        }
    }
}

impl ReplicaClient {
    /// Return the base URL of this replica.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Create a new client pointing at a replica's base URL.
    ///
    /// `base_url` should be like `http://127.0.0.1:3001`.
    pub fn new(base_url: String) -> Self {
        ReplicaClient {
            base_url,
            http_client: reqwest::Client::new(),
        }
    }

    /// Find the top-k most similar tokens to an embedding.
    pub async fn find_neighbors(
        &self,
        embedding: &[f32],
        k: usize,
    ) -> Result<Vec<(usize, f32)>, TransportError> {
        let url = format!("{}/neighbors", self.base_url);

        let resp = self
            .http_client
            .post(&url)
            .json(&serde_json::json!({
                "embedding": embedding,
                "k": k,
            }))
            .send()
            .await
            .map_err(|e| TransportError::Network(format!("neighbors request failed: {}", e)))?;

        let body: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| TransportError::Deserialization(e.to_string()))?;

        let neighbors: Vec<(usize, f32)> = body["neighbors"]
            .as_array()
            .ok_or_else(|| TransportError::Deserialization("missing neighbors array".into()))?
            .iter()
            .map(|v| {
                let token_id = v["token_id"].as_u64().unwrap_or(0) as usize;
                let score = v["score"].as_f64().unwrap_or(0.0) as f32;
                (token_id, score)
            })
            .collect();

        Ok(neighbors)
    }

    /// Create with a custom HTTP client (useful for shared connection pooling).
    pub fn with_client(base_url: String, http_client: reqwest::Client) -> Self {
        ReplicaClient {
            base_url,
            http_client,
        }
    }

    /// Check if the replica is healthy.
    pub async fn health_check(&self) -> Result<HealthInfo, TransportError> {
        let url = format!("{}/health", self.base_url);
        let resp = self
            .http_client
            .get(&url)
            .send()
            .await
            .map_err(|e| TransportError::Network(format!("health check failed: {}", e)))?;

        resp.json::<HealthInfo>()
            .await
            .map_err(|e| TransportError::Deserialization(e.to_string()))
    }

    /// Send a query vector to this replica and get the answer.
    pub async fn send_query(
        &self,
        query: &[FieldElement],
        config: &TransportConfig,
    ) -> Result<Vec<FieldElement>, TransportError> {
        let url = format!("{}/answer", self.base_url);
        let query_raw: Vec<u32> = query.iter().map(|e| e.value()).collect();
        let body = QueryRequest {
            query: query_raw,
        };

        let mut attempt = 0;
        loop {
            let result = self
                .http_client
                .post(&url)
                .json(&body)
                .timeout(config.replica_timeout)
                .send()
                .await;

            match result {
                Ok(resp) => {
                    if resp.status().is_success() {
                        let answer: AnswerResponse = resp
                            .json()
                            .await
                            .map_err(|e| TransportError::Deserialization(e.to_string()))?;
                        return Ok(answer
                            .answer
                            .iter()
                            .map(|&v| FieldElement::new(v))
                            .collect());
                    }
                    let status = resp.status();
                    let body = resp.text().await.unwrap_or_default();
                    error!(
                        "replica {} returned {}: {}",
                        self.base_url, status, body
                    );
                    return Err(TransportError::ReplicaError(status.as_u16(), body));
                }
                Err(e) => {
                    attempt += 1;
                    if attempt > config.max_retries {
                        return Err(TransportError::Network(format!(
                            "replica {} unreachable after {} retries: {}",
                            self.base_url, config.max_retries, e
                        )));
                    }
                    let delay = config.retry_base_delay * 2u32.pow(attempt - 1);
                    debug!(
                        "retry {}/{} for {} after {:?}: {}",
                        attempt, config.max_retries, self.base_url, delay, e
                    );
                    tokio::time::sleep(delay).await;
                }
            }
        }
    }
}

/// Fan out a set of queries to all replicas in parallel.
///
/// Returns one answer vector per replica. Uses `JoinSet` for concurrent execution.
/// Each replica task is wrapped in a timeout and tracing span.
pub async fn fan_out_queries(
    clients: &[ReplicaClient],
    queries: &[Vec<FieldElement>],
    config: &TransportConfig,
) -> Result<Vec<Vec<FieldElement>>, TransportError> {
    assert_eq!(
        clients.len(),
        queries.len(),
        "number of clients ({}) must match number of query sets ({})",
        clients.len(),
        queries.len()
    );

    let mut join_set = JoinSet::new();

    for (i, (client, query)) in clients.iter().zip(queries.iter()).enumerate() {
        let client = client.clone();
        let query = query.clone();
        let config = config.clone();
        let span = info_span!("replica_request", replica = i, url = %client.base_url);

        join_set.spawn(
            async move {
                tokio::time::timeout(config.replica_timeout, client.send_query(&query, &config))
                    .await
                    .map_err(|_| TransportError::Timeout(format!(
                        "replica {} timed out after {:?}",
                        client.base_url, config.replica_timeout
                    )))?
            }
            .instrument(span),
        );
    }

    let n = clients.len();
    let mut answers = Vec::with_capacity(n);

    while let Some(result) = join_set.join_next().await {
        match result {
            Ok(Ok(answer)) => answers.push(answer),
            Ok(Err(e)) => {
                error!("replica request failed: {}", e);
                // Continue collecting other answers if we have enough replicas
                // For additive PIR, we need all N answers for correct decoding
                // (with SPIR, we could tolerate some failures)
            }
            Err(join_error) => {
                error!("replica task panicked: {}", join_error);
            }
        }
    }

    if answers.len() < n {
        return Err(TransportError::NotEnoughReplicas {
            expected: n,
            received: answers.len(),
        });
    }

    Ok(answers)
}

/// Fan out queries for multiple tokens (batch mode).
///
/// Each token gets its own set of queries, all sent in parallel.
/// Returns one Vec<Vec<FieldElement>> per token (decoded embeddings).
pub async fn fan_out_batch(
    clients: &[ReplicaClient],
    all_query_sets: &[Vec<Vec<FieldElement>>], // [token][replica][vocab]
    config: &TransportConfig,
) -> Result<Vec<Vec<Vec<FieldElement>>>, TransportError> {
    let mut join_set = JoinSet::new();

    for (token_idx, query_set) in all_query_sets.iter().enumerate() {
        let clients: Vec<ReplicaClient> = clients.to_vec();
        let query_set = query_set.clone();
        let config = config.clone();

        join_set.spawn(async move {
            let answers = fan_out_queries(&clients, &query_set, &config).await?;
            Ok::<_, TransportError>((token_idx, answers))
        });
    }

    let n_tokens = all_query_sets.len();
    let mut results: Vec<Option<Vec<Vec<FieldElement>>>> = vec![None; n_tokens];

    while let Some(result) = join_set.join_next().await {
        match result {
            Ok(Ok((idx, answers))) => results[idx] = Some(answers),
            Ok(Err(e)) => error!("batch fan-out failed for token: {}", e),
            Err(e) => error!("batch task panicked: {}", e),
        }
    }

    let all_answers: Vec<Vec<Vec<FieldElement>>> = results
        .into_iter()
        .map(|opt| opt.expect("missing result for token in batch fan-out"))
        .collect();

    Ok(all_answers)
}

/// Transport errors.
#[derive(Debug)]
pub enum TransportError {
    Network(String),
    Timeout(String),
    ReplicaError(u16, String),
    Deserialization(String),
    NotEnoughReplicas { expected: usize, received: usize },
}

impl std::fmt::Display for TransportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TransportError::Network(msg) => write!(f, "network error: {}", msg),
            TransportError::Timeout(msg) => write!(f, "timeout: {}", msg),
            TransportError::ReplicaError(code, msg) => {
                write!(f, "replica error ({}): {}", code, msg)
            }
            TransportError::Deserialization(msg) => write!(f, "deserialization error: {}", msg),
            TransportError::NotEnoughReplicas { expected, received } => {
                write!(
                    f,
                    "not enough replicas: need {}, got {}",
                    expected, received
                )
            }
        }
    }
}

impl std::error::Error for TransportError {}

// ---- Wire types ----

#[derive(Debug, Serialize)]
struct QueryRequest {
    query: Vec<u32>,
}

#[derive(Debug, Deserialize)]
struct AnswerResponse {
    answer: Vec<u32>,
}

#[derive(Debug, Deserialize)]
pub struct HealthInfo {
    pub status: String,
    pub vocab_size: usize,
    pub d_model: usize,
    pub scale: f32,
}

#[cfg(test)]
mod tests {
    // Transport tests require running replica servers.
    // These are integration tests — see tests/ directory.
}

use clap::{Parser, Subcommand};
use pir_core::scheme::additive::AdditivePir;
use pir_core::scheme::PirScheme;
use pir_hf_loader::load_embedding_table;
use pir_transport::{fan_out_queries, ReplicaClient, TransportConfig};
use rand_chacha::rand_core::SeedableRng;
use std::path::PathBuf;
use std::sync::Arc;
use tracing::info;

mod demo;

/// PIR-LLM: Private Information Retrieval for local LLM embedding tables.
#[derive(Parser)]
#[command(name = "pir-llm", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Retrieve a single token's embedding privately.
    Query {
        /// Path to the model safetensors file.
        #[arg(short, long)]
        model: PathBuf,

        /// Token ID to retrieve privately.
        #[arg(short, long)]
        token_id: usize,

        /// Comma-separated replica URLs (e.g., http://127.0.0.1:3001,http://127.0.0.1:3002).
        #[arg(short, long, default_value = "http://127.0.0.1:3001,http://127.0.0.1:3002")]
        replicas: String,

        /// Timeout per replica in milliseconds.
        #[arg(long, default_value = "500")]
        timeout_ms: u64,
    },

    /// Start replica servers locally (for development/testing).
    Serve {
        /// Path to the model safetensors file.
        #[arg(short, long)]
        model: PathBuf,

        /// Number of replicas to start.
        #[arg(short, long, default_value = "2")]
        replicas: usize,

        /// Base port number (replicas get base_port, base_port+1, ...).
        #[arg(long, default_value = "3001")]
        base_port: u16,

        /// Path to the pir-replica binary.
        #[arg(long, default_value = "pir-replica")]
        replica_binary: String,
    },

    /// Start the web demo UI for interactive PIR queries.
    Demo {
        /// Path to the model directory (containing safetensors + tokenizer.json).
        #[arg(short, long)]
        model: PathBuf,

        /// Comma-separated replica URLs.
        #[arg(short, long, default_value = "http://127.0.0.1:3001,http://127.0.0.1:3002")]
        replicas: String,

        /// Port for the demo web server.
        #[arg(long, default_value = "8080")]
        port: u16,
    },
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt::init();

    let cli = Cli::parse();

    match cli.command {
        Command::Query {
            model,
            token_id,
            replicas,
            timeout_ms,
        } => {
            run_query(&model, token_id, &replicas, timeout_ms).await;
        }
        Command::Serve {
            model,
            replicas,
            base_port,
            replica_binary,
        } => {
            run_serve(&model, replicas, base_port, &replica_binary).await;
        }
        Command::Demo {
            model,
            replicas,
            port,
        } => {
            let replica_urls: Vec<String> = replicas
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();

            if let Err(e) = demo::run_demo_server(&model, replica_urls, port).await {
                eprintln!("Demo server error: {}", e);
                std::process::exit(1);
            }
        }
    }
}

async fn run_query(model_path: &PathBuf, token_id: usize, replicas: &str, timeout_ms: u64) {
    // Load the embedding table
    info!("Loading embedding table from {:?}", model_path);
    let table = load_embedding_table(model_path).expect("failed to load model");

    info!(
        "Loaded: vocab_size={}, d_model={}, scale={:.6}",
        table.vocab_size, table.d_model, table.scale
    );

    if token_id >= table.vocab_size {
        eprintln!(
            "error: token_id {} out of range (vocab_size={})",
            token_id, table.vocab_size
        );
        std::process::exit(1);
    }

    // Build PIR scheme
    let replica_urls: Vec<&str> = replicas.split(',').map(|s| s.trim()).collect();
    let n_replicas = replica_urls.len();
    assert!(n_replicas >= 2, "need at least 2 replicas");

    let scheme = AdditivePir::new(table.vocab_size, n_replicas);

    // Build replica clients
    let clients: Vec<ReplicaClient> = replica_urls
        .iter()
        .map(|url| ReplicaClient::new(url.to_string()))
        .collect();

    let config = TransportConfig {
        replica_timeout: std::time::Duration::from_millis(timeout_ms),
        ..Default::default()
    };

    // Verify all replicas are healthy
    info!("Checking replica health...");
    for client in &clients {
        match client.health_check().await {
            Ok(h) => info!(
                "  {} OK (vocab={}, d_model={})",
                client.base_url(),
                h.vocab_size,
                h.d_model
            ),
            Err(e) => {
                eprintln!("error: replica {} unhealthy: {}", client.base_url(), e);
                std::process::exit(1);
            }
        }
    }

    // Generate queries
    info!("Generating PIR queries for token_id={}", token_id);
    let mut rng = rand_chacha::ChaCha20Rng::from_entropy();
    let query_set = scheme.generate_queries(token_id, &mut rng);

    // Fan out to replicas
    info!("Sending queries to {} replicas...", n_replicas);
    let start = std::time::Instant::now();
    let answers = fan_out_queries(&clients, &query_set.queries, &config)
        .await
        .expect("failed to get answers from replicas");
    let elapsed = start.elapsed();

    // Decode
    let decoded = scheme.decode(&answers);

    // Dequantize
    let embedding_f32 = table.dequantize(
        &decoded
            .iter()
            .map(|e| {
                let v = e.value();
                // Convert F_q value back to i16
                if v > pir_core::field::M31 / 2 {
                    -((pir_core::field::M31 - v) as i32) as i16
                } else {
                    v as i16
                }
            })
            .collect::<Vec<i16>>(),
    );

    info!(
        "Retrieved embedding for token {} in {:?} ({:.1} ms)",
        token_id,
        elapsed,
        elapsed.as_secs_f64() * 1000.0
    );

    // Print first 8 dimensions as a preview
    let preview: Vec<String> = embedding_f32
        .iter()
        .take(8)
        .map(|x| format!("{:.6}", x))
        .collect();
    println!(
        "embedding[{}] = [{}...] ({} dims)",
        token_id,
        preview.join(", "),
        embedding_f32.len()
    );

    // Verify against direct lookup
    let expected = table.get_embedding(token_id);
    let deq_expected = table.dequantize(expected);
    let mut max_error: f32 = 0.0;
    for (a, b) in embedding_f32.iter().zip(&deq_expected) {
        let err = (a - b).abs();
        if err > max_error {
            max_error = err;
        }
    }
    info!("Max dequantization error vs direct lookup: {:.9}", max_error);
}

async fn run_serve(model_path: &PathBuf, n_replicas: usize, base_port: u16, replica_binary: &str) {
    // Verify the model can be loaded before spawning replicas
    info!("Verifying model at {:?}", model_path);
    let table = load_embedding_table(model_path).expect("failed to load model");
    info!(
        "Model OK: vocab_size={}, d_model={}",
        table.vocab_size, table.d_model
    );

    let model_path = Arc::new(model_path.canonicalize().expect("model path not found"));

    info!(
        "Starting {} replicas on ports {}-{}...",
        n_replicas,
        base_port,
        base_port + n_replicas as u16 - 1
    );

    let mut children = Vec::new();

    for i in 0..n_replicas {
        let port = base_port + i as u16;
        let model = model_path.clone();
        let binary = replica_binary.to_string();

        let child = std::process::Command::new(&binary)
            .arg(model.as_os_str())
            .arg(port.to_string())
            .stdout(std::process::Stdio::inherit())
            .stderr(std::process::Stdio::inherit())
            .spawn()
            .unwrap_or_else(|e| {
                panic!(
                    "failed to start replica {} on port {}: {} (binary: {})",
                    i, port, e, binary
                )
            });

        info!("  Replica {}: pid={}, port={}", i, child.id(), port);
        children.push(child);
    }

    info!("All replicas started. Press Ctrl+C to stop.");

    // Wait for Ctrl+C
    tokio::signal::ctrl_c().await.ok();
    info!("Shutting down replicas...");

    for (i, child) in children.iter_mut().enumerate() {
        child.kill().ok();
        child.wait().ok();
        info!("  Replica {} stopped", i);
    }

    info!("All replicas stopped.");
}

# pir-llm: Private Information Retrieval for LLM Embeddings

Retrieve token embeddings from any HuggingFace language model **without revealing which token you looked up**. Uses an N-server additive PIR scheme with information-theoretic privacy guarantees.

Works with real models — tested with Phi-3.5-mini (3.8B), SmolLM2 (135M), and any safetensors-format model.

## Architecture

```mermaid
flowchart TB
    subgraph Client["Client (pir-llm CLI / Demo Server)"]
        Input["Input Text<br/>e.g. 'king'"]
        Tokenizer["Greedy Tokenizer<br/>from tokenizer.json"]
        PIRGen["PIR Query Generator<br/>AdditivePir scheme"]
        Decode["Answer Decoder<br/>Σ answers = e<sub>θ</sub> · E"]
        Dequant["Dequantizer<br/>i16 × scale → f32"]
        Neighbors["Neighbor Lookup<br/>top-k similar tokens by dot product"]
    end

    subgraph Replicas["PIR Replicas (N servers, all hold full table)"]
        R1["Replica 1<br/>q<sub>1</sub> · E mod M31"]
        R2["Replica 2<br/>q<sub>2</sub> · E mod M31"]
        Rdot["..."]
        RN["Replica N<br/>q<sub>N</sub> · E mod M31"]
    end

    subgraph Storage["Model Storage"]
        HF["HuggingFace safetensors<br/>BF16 / F16 / F32"]
        Quant["Symmetric Quantization<br/>f32 → i16"]
        Shard["EmbeddingShard<br/>[vocab_size × d_model] i16"]
    end

    subgraph UI["Web Demo UI (neo-brutalist)"]
        Viz["Replica View<br/>query vector strip charts"]
        Embed["Embedding<br/>bar chart, 64 dims"]
        Resp["LLM Response<br/>similar tokens as conversational text"]
        Sim["Similarity Matrix<br/>pairwise cosine similarities"]
        Hist["Query History<br/>timeline of past queries"]
    end

    Input --> Tokenizer --> PIRGen
    PIRGen -->|"q<sub>1</sub> (uniform random)"| R1
    PIRGen -->|"q<sub>2</sub> (uniform random)"| R2
    PIRGen -->|"q<sub>N</sub> = e<sub>θ</sub> − Σq<sub>i</sub>"| RN
    R1 --> Decode
    R2 --> Decode
    RN --> Decode
    Decode --> Dequant --> Neighbors
    Dequant --> Embed
    Neighbors --> Resp
    Neighbors --> Sim
    Dequant --> Hist
    Dequant --> Viz

    HF --> Quant --> Shard --> R1
    Shard --> R2
    Shard --> RN
```

## How it works

The system lets a client look up `EmbeddingTable[token_id]` without any single server learning which `token_id` was queried. It generalizes Chor et al.'s 2-server PIR scheme to N servers:

1. **Query generation**: To retrieve token `θ`, the client generates `N-1` random query vectors and sets the Nth as `e_θ − Σ(others)`. Each replica sees only uniform random noise.
2. **Replica computation**: Each replica computes `answer_j = query_j · EmbeddingTable` (dot product in the prime field `F_q` where `q = 2³¹ − 1`), returning one field element per embedding dimension.
3. **Decoding**: The client sums all answers: `Σ answer_j = (Σ query_j) · E = e_θ · E = EmbeddingTable[θ]`.

**Privacy guarantee**: Each individual replica sees a vector indistinguishable from uniform random over the field. With up to `N−2` colluding replicas, privacy remains information-theoretically secure. This is not computational — it's mathematically guaranteed.

### Response generation

After privately retrieving the embedding, the demo finds the **top-k semantically similar tokens** by dot product against the full embedding table. This simulates what an LLM would output — for example, querying "king" produces similar tokens like "queen", "monarch", "rey" (Spanish), "König" (German), demonstrating that embeddings encode genuine semantic relationships across languages.

## Web demo

A live visualization UI is built in:

```bash
# 1. Start replicas with a model
./target/release/pir-replica ./model/model-00001-of-00002.safetensors 3001 &
./target/release/pir-replica ./model/model-00001-of-00002.safetensors 3002 &

# 2. Launch the demo UI
./target/release/pir-llm demo --model ./model --port 8080

# 3. Open http://localhost:8080
```

### What the demo shows

- **LLM Response**: Semantically similar tokens displayed as a conversational response, simulating what an LLM would say — while all lookups are privately computed.
- **Query distribution**: A color-coded strip chart of what each replica's query vector looks like. Replicas 1..N−1 see uniform random noise; replica N sees a structured correction. All three are statistically indistinguishable — visually confirming the privacy guarantee.
- **Embedding bar chart**: The retrieved embedding vector rendered as a bar chart (first 64 dimensions).
- **Cosine similarity matrix**: Pairwise similarities between all queried words, computed from the privately-retrieved embeddings. Demonstrates that the embeddings encode real semantic relationships even though each query was private.
- **Query history**: Timeline of past queries with timing (typically 25−50ms for a 32K-vocab model).

### Example responses

From Phi-3.5-mini (3.8B), embeddings retrieved via PIR with zero error:

| Query | LLM Response (similar tokens) |
|---|---|
| `hello` | hello hi bye yes sorry okay |
| `king` | King Kings rey queen König roi monarch |
| `Paris` | París London Berlin France Rome Tokyo French |
| `computer` | Computer computers PC machine software laptop |
| `good morning` | Good great better bad nice excellent |

### Example similarity matrix

```
                 science  computer    queen     king      dog      cat     Rome   Berlin   France   London    Paris
       science     1.000     0.052    0.024   -0.018    0.008    0.039    0.006    0.046    0.074    0.003    0.039
      computer     0.052     1.000    0.026    0.017    0.062    0.036   -0.040    0.023    0.024    0.019   -0.002
         queen     0.024     0.026    1.000    0.161    0.017    0.044    0.011   -0.011    0.047    0.015    0.014
          king    -0.018     0.017    0.161    1.000    0.062    0.064    0.038    0.023    0.075    0.043    0.045
           dog     0.008     0.062    0.017    0.062    1.000    0.231    0.002    0.002    0.019    0.031   -0.001
           cat     0.039     0.036    0.044    0.064    0.231    1.000    0.012   -0.015    0.026   -0.011    0.001
          Rome     0.006    -0.040    0.011    0.038    0.002    0.012    1.000    0.140    0.107    0.105    0.162
        Berlin     0.046     0.023   -0.011    0.023    0.002   -0.015    0.140    1.000    0.104    0.158    0.201
        France     0.074     0.024    0.047    0.075    0.019    0.026    0.107    0.104    1.000    0.096    0.192
        London     0.003     0.019    0.015    0.043    0.031   -0.011    0.105    0.158    0.096    1.000    0.207
         Paris     0.039    -0.002    0.014    0.045   -0.001    0.001    0.162    0.201    0.192    0.207    1.000
```

City pairs (Paris-London 0.21, Berlin-Rome 0.14) and animal pairs (cat-dog 0.23) cluster together. Unrelated pairs (science-king −0.02) are near zero.

## Quick start (CLI)

### 1. Build

```bash
cargo build --release
```

### 2. Get a model

Any HuggingFace model with safetensors format works. The loader auto-detects embedding tensors from common architectures (Llama, GPT-NeoX, GPT-2, Qwen, Phi, etc.). Supports F32, BF16, and F16 dtypes.

```bash
# Example: Phi-3.5-mini-instruct (3.8B, ~7.1 GB total)
pip install huggingface_hub
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('microsoft/Phi-3.5-mini-instruct', local_dir='./model')
"
```

For sharded models, point the loader at the shard containing the embedding table (usually the first shard, e.g. `model-00001-of-00002.safetensors`).

### 3. Start replicas

```bash
./target/release/pir-replica ./model/model-00001-of-00002.safetensors 3001 &
./target/release/pir-replica ./model/model-00001-of-00002.safetensors 3002 &
```

Or use the CLI to manage them:

```bash
./target/release/pir-llm serve --model ./model/model-00001-of-00002.safetensors --replicas 2
```

### 4. Query privately

By numeric token ID:

```bash
./target/release/pir-llm query \
  --model ./model/model-00001-of-00002.safetensors \
  --token-id 42 \
  --replicas "http://127.0.0.1:3001,http://127.0.0.1:3002"
```

Output:

```
Retrieved embedding for token 42 in 9.8ms
embedding[42] = [-0.070795, -0.027615, -0.038577, ...] (3072 dims)
Max dequantization error vs direct lookup: 0.000000000
```

## Technical details

### Field arithmetic

All computation happens over the Mersenne prime field `F_q` where `q = 2³¹ − 1 = 2147483647`. This enables fast modular reduction using the identity `x mod (2³¹ − 1) ≡ (x & M31) + (x >> 31)`. No division needed — just shift, mask, and add. All operations are constant-time to prevent timing side-channels (via the `subtle` crate).

### Embedding quantization

Float32/BF16 embeddings are symmetrically quantized to int16 during loading:

- `scale = max(|values|) / 32767`
- `q(x) = round(x / scale)`, clamped to `[−32768, 32767]`

This preserves the embedding geometry: SNR for typical embedding distributions (σ ≈ 0.02−0.05 for Qwen-style models) exceeds 80 dB. The quantized i16 values are mapped into the prime field for the PIR computation, then converted back and dequantized upon retrieval.

### Protocol properties

| Property | Value |
|---|---|
| Privacy | Information-theoretic (not computational) |
| Communication | O(N · vocab_size) per query |
| Computation per replica | O(vocab_size · d_model) |
| Subpacketization | Zero — works for any vocab_size |
| Collusion tolerance | Up to N−2 replicas |

## Project layout

```
crates/
├── pir-core/src/
│   ├── field.rs              # FieldElement over M31 (constant-time)
│   ├── scheme/mod.rs         # PirScheme trait + QuerySet
│   └── scheme/additive.rs    # AdditivePir: N-server scheme
├── pir-hf-loader/src/
│   ├── lib.rs                # Safetensors loading, BF16/F16/F32 support
│   └── quantize.rs           # f32 ↔ i16 symmetric quantization
├── pir-server/src/
│   ├── main.rs               # Axum HTTP server (pir-replica binary)
│   │                         #   POST /answer  — PIR dot product
│   │                         #   POST /neighbors — semantic similarity search
│   │                         #   GET  /health
│   └── shard.rs              # EmbeddingShard + parallel dot product (Rayon)
├── pir-transport/src/
│   └── lib.rs                # ReplicaClient, fan_out_queries, retries
└── pir-sdk/src/
    ├── cli.rs                # pir-llm binary (query, serve, demo)
    ├── demo.rs               # Web demo server with live visualization
    │                         #   POST /api/query  — PIR lookup + neighbors
    │                         #   GET  /api/stats
    │                         #   GET  /           — embedded HTML UI
    └── lib.rs                # Public API
demo/
├── server.py                 # Python demo server (optional, slower)
└── static/index.html         # Web UI (served by Rust demo server)
```

## Dependencies

| Dependency | Purpose |
|---|---|
| **safetensors** | Load HuggingFace model files |
| **axum** + **reqwest** | HTTP server and client |
| **rayon** | Parallel dot product + neighbor search |
| **subtle** | Constant-time field operations |
| **rand_chacha** | CSPRNG for query generation |
| **clap** | CLI argument parsing |

## Roadmap

- **Phase 1 (complete)**: Additive PIR scheme, HTTP transport, safetensors loader, CLI, web demo UI with neighbor-based response generation
- **Phase 2 (planned)**: gRPC transport with streaming, replica sharding for larger models
- **Phase 3 (planned)**: On-device inference with Candle, single-server SPIR

## License

MIT

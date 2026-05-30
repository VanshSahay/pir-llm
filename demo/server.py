"""
PIR-LLM Live Demo Server

Implements the PIR client protocol (M31 field + additive scheme) in Python,
talks to Rust replicas, and serves a web UI for live visualization.
"""

import json
import os
import random
import struct
import time
import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import aiohttp
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ── M31 field arithmetic ───────────────────────────────────────────

M31: int = 0x7FFFFFFF  # 2^31 - 1


def reduce_m31(x: int) -> int:
    """Reduce an arbitrary integer mod M31 using the Mersenne property."""
    x = x & ((1 << 62) - 1)  # keep it bounded for repeated application
    while x >= M31:
        lo = x & M31
        hi = x >> 31
        x = lo + hi
    return x if x < M31 else x - M31


def add_m31(a: int, b: int) -> int:
    return reduce_m31(a + b)


def sub_m31(a: int, b: int) -> int:
    return reduce_m31(a + M31 - b)


def mul_m31(a: int, b: int) -> int:
    return reduce_m31(a * b)


def random_element() -> int:
    return random.randint(0, M31 - 1)


# ── Additive PIR scheme ────────────────────────────────────────────


def generate_queries(theta: int, vocab_size: int, n_replicas: int) -> list[list[int]]:
    """Generate PIR query vectors using the additive N-server scheme."""
    queries = []
    for _ in range(n_replicas - 1):
        queries.append([random_element() for _ in range(vocab_size)])

    # Last query = e_theta - sum of previous
    last = [0] * vocab_size
    last[theta] = 1
    for q in queries:
        for i in range(vocab_size):
            last[i] = sub_m31(last[i], q[i])
    queries.append(last)
    return queries


# ── HTTP client to Rust replicas ───────────────────────────────────


async def replica_health(session: aiohttp.ClientSession, base_url: str) -> dict:
    async with session.get(f"{base_url}/health") as resp:
        return await resp.json()


async def replica_answer(
    session: aiohttp.ClientSession, base_url: str, query: list[int]
) -> list[int]:
    async with session.post(
        f"{base_url}/answer", json={"query": query}, timeout=aiohttp.ClientTimeout(total=30)
    ) as resp:
        data = await resp.json()
        return data["answer"]


# ── App state ──────────────────────────────────────────────────────

app = FastAPI(title="PIR-LLM Demo")

# Will be set at startup
MODEL_PATH: Path | None = None
REPLICA_URLS: list[str] = []
TOKENIZER = None
VOCAB_SIZE: int = 0
D_MODEL: int = 0
SCALE: float = 1.0
QUERY_HISTORY: list[dict] = []
TOKEN_ID_TO_WORD: dict[int, str] = {}

# Stats for the query distribution visualization
_LAST_QUERY_VECTORS: list[list[int]] | None = None
_LAST_QUERIED_TOKEN: int | None = None


def load_tokenizer_vocab(model_dir: Path) -> dict[int, str]:
    """Load a simple token-id-to-word mapping from the tokenizer.json."""
    tok_path = model_dir / "tokenizer.json"
    if not tok_path.exists():
        return {}

    with open(tok_path) as f:
        data = json.load(f)

    vocab = data.get("model", {}).get("vocab", {})
    # Invert: word -> id becomes id -> word
    id_to_word = {}
    for word, tid in vocab.items():
        id_to_word[tid] = word

    # Also try added_tokens
    for entry in data.get("added_tokens", []):
        id_to_word[entry["id"]] = entry["content"]

    return id_to_word


# ── API routes ────────────────────────────────────────────────────


class QueryRequest(BaseModel):
    text: str
    replicas: str = ""  # comma-separated override


@app.post("/api/query")
async def api_query(req: QueryRequest):
    global _LAST_QUERY_VECTORS, _LAST_QUERIED_TOKEN, QUERY_HISTORY

    if not TOKENIZER:
        raise HTTPException(500, "Tokenizer not loaded")

    replica_urls = (
        [r.strip() for r in req.replicas.split(",") if r.strip()]
        if req.replicas
        else REPLICA_URLS
    )
    n_replicas = len(replica_urls)

    # Tokenize
    encoded = TOKENIZER.encode(req.text)
    token_ids = encoded.ids

    if not token_ids:
        raise HTTPException(400, f"No tokens found for '{req.text}'")

    # For multi-token input, query each token
    results = []
    total_start = time.perf_counter()

    async with aiohttp.ClientSession() as session:
        for token_id in token_ids:
            t_start = time.perf_counter()

            # Generate PIR queries
            queries = generate_queries(token_id, VOCAB_SIZE, n_replicas)

            # Fan out to replicas and get answers
            answers = []
            for i, url in enumerate(replica_urls):
                ans = await replica_answer(session, url, queries[i])
                answers.append(ans)

            # Decode: sum all answers mod M31
            decoded = [0] * D_MODEL
            for ans in answers:
                for d in range(D_MODEL):
                    decoded[d] = add_m31(decoded[d], ans[d])

            t_elapsed = (time.perf_counter() - t_start) * 1000

            # Convert field elements back to i16, then to f32
            embedding = []
            for v in decoded:
                if v > M31 // 2:
                    iv = -(M31 - v)
                else:
                    iv = v
                embedding.append(round(iv * SCALE, 8))

            word = TOKEN_ID_TO_WORD.get(token_id, f"<{token_id}>")
            results.append(
                {
                    "token_id": token_id,
                    "word": word,
                    "embedding": embedding,
                    "time_ms": round(t_elapsed, 1),
                }
            )

    total_elapsed = (time.perf_counter() - total_start) * 1000

    # Save query vectors from the last token for visualization
    _LAST_QUERY_VECTORS = queries
    _LAST_QUERIED_TOKEN = token_ids[-1] if token_ids else None

    # Save to history
    entry = {
        "text": req.text,
        "token_ids": token_ids,
        "results": results,
        "total_time_ms": round(total_elapsed, 1),
    }
    QUERY_HISTORY.insert(0, entry)
    if len(QUERY_HISTORY) > 50:
        QUERY_HISTORY = QUERY_HISTORY[:50]

    # Compute pairwise similarities between all historical words
    all_words = []
    all_embeddings = []
    for h in QUERY_HISTORY:
        for r in h["results"]:
            if r["word"] not in all_words:
                all_words.append(r["word"])
                all_embeddings.append(r["embedding"])

    # Cosine similarities for the matrix
    from math import sqrt

    sim_matrix = []
    for i, (w1, e1) in enumerate(zip(all_words, all_embeddings)):
        row = []
        for j, (w2, e2) in enumerate(zip(all_words, all_embeddings)):
            if i == j:
                row.append(1.0)
            elif i < j:
                dot = sum(a * b for a, b in zip(e1, e2))
                n1 = sqrt(sum(a * a for a in e1))
                n2 = sqrt(sum(b * b for b in e2))
                row.append(round(dot / (n1 * n2 + 1e-10), 4))
            else:
                row.append(sim_matrix[j][i])
        sim_matrix.append(row)

    # Prepare query vector visualization data
    viz_queries = None
    if _LAST_QUERY_VECTORS:
        viz_queries = []
        for qi, qvec in enumerate(_LAST_QUERY_VECTORS):
            # Sample first 200 elements + statistics
            sample = qvec[:200] if len(qvec) > 200 else qvec
            vals = sorted(qvec)
            viz_queries.append(
                {
                    "replica": qi,
                    "sample": sample,
                    "min": min(qvec),
                    "max": max(qvec),
                    "mean": round(sum(qvec) / len(qvec) / M31, 4),  # normalized
                    "std": round(
                        (sum((x - sum(qvec) / len(qvec)) ** 2 for x in qvec) / len(qvec)) ** 0.5
                        / M31,
                        4,
                    ),
                    "label": f"Replica {qi + 1}" + (" (random)" if qi < n_replicas - 1 else " (key)"),
                }
            )

    return {
        "results": results,
        "total_time_ms": round(total_elapsed, 1),
        "vocab_size": VOCAB_SIZE,
        "d_model": D_MODEL,
        "n_replicas": n_replicas,
        "query_vectors": viz_queries,
        "queried_token": _LAST_QUERIED_TOKEN,
        "sim_words": all_words,
        "sim_matrix": sim_matrix,
        "history": [
            {"text": h["text"], "tokens": len(h["token_ids"]), "time_ms": h["total_time_ms"]}
            for h in QUERY_HISTORY[:20]
        ],
    }


@app.get("/api/stats")
async def api_stats():
    return {
        "vocab_size": VOCAB_SIZE,
        "d_model": D_MODEL,
        "scale": SCALE,
        "replicas": REPLICA_URLS,
        "model_path": str(MODEL_PATH) if MODEL_PATH else None,
        "queries_served": len(QUERY_HISTORY),
    }


# ── Startup ────────────────────────────────────────────────────────


@app.on_event("startup")
async def startup():
    global MODEL_PATH, REPLICA_URLS, TOKENIZER, VOCAB_SIZE, D_MODEL, SCALE
    global TOKEN_ID_TO_WORD

    import sys

    # Parse args
    args = sys.argv[1:] if len(sys.argv) > 1 else []
    model_arg = None
    replicas_arg = "http://127.0.0.1:3001,http://127.0.0.1:3002"
    port = 8080

    i = 0
    while i < len(args):
        if args[i] == "--model" and i + 1 < len(args):
            model_arg = args[i + 1]
            i += 2
        elif args[i] == "--replicas" and i + 1 < len(args):
            replicas_arg = args[i + 1]
            i += 2
        elif args[i] == "--port" and i + 1 < len(args):
            port = int(args[i + 1])
            i += 2
        else:
            i += 1

    # Model path
    if model_arg:
        MODEL_PATH = Path(model_arg)
    else:
        # Auto-detect
        for p in [Path("demo-model"), Path("test-model"), Path("model")]:
            if p.exists():
                MODEL_PATH = p
                break

    if not MODEL_PATH or not MODEL_PATH.exists():
        print(f"Error: model directory not found. Use --model <path>")
        print(f"  Looked in: demo-model/, test-model/, model/")
        import sys

        sys.exit(1)

    REPLICA_URLS = [r.strip() for r in replicas_arg.split(",") if r.strip()]

    # Load tokenizer
    try:
        from tokenizers import Tokenizer

        tok_path = MODEL_PATH / "tokenizer.json"
        if tok_path.exists():
            TOKENIZER = Tokenizer.from_file(str(tok_path))
            print(f"Loaded tokenizer from {tok_path}")
        else:
            print("No tokenizer.json found, using fallback")
    except ImportError:
        print("tokenizers package not installed, using fallback")

    # Load id-to-word mapping
    TOKEN_ID_TO_WORD = load_tokenizer_vocab(MODEL_PATH)
    print(f"Loaded {len(TOKEN_ID_TO_WORD):,} token id → word mappings")

    # Get vocab/d_model from a replica health check
    async with aiohttp.ClientSession() as session:
        for url in REPLICA_URLS:
            try:
                health = await replica_health(session, url)
                VOCAB_SIZE = health["vocab_size"]
                D_MODEL = health["d_model"]
                SCALE = health["scale"]
                print(
                    f"Connected to replica {url}: vocab={VOCAB_SIZE:,}, d_model={D_MODEL}, scale={SCALE:.8f}"
                )
            except Exception as e:
                print(f"Warning: replica {url} not reachable: {e}")

    print(f"\n  PIR-LLM Demo UI → http://localhost:{port}\n")


# ── Static files ───────────────────────────────────────────────────

STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(exist_ok=True)


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


def main():
    import uvicorn

    port = 8080
    args = __import__("sys").argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--port" and i + 1 < len(args):
            port = int(args[i + 1])
            i += 2
        else:
            i += 1

    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")


if __name__ == "__main__":
    main()

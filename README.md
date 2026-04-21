# VectorDB - Build a Vector Database from Scratch in JavaScript

A fully working Vector Database built from scratch in JavaScript with a web UI.
Implements HNSW, KD-Tree, and Brute Force search algorithms side-by-side, plus a RAG pipeline powered by a local LLM via Ollama.

Built as an educational project to show how production vector databases like Pinecone, Weaviate, and Chroma work under the hood.

---

## What This Project Does

| Feature | Description |
|---|---|
| 3 Search Algorithms | HNSW (production-grade), KD-Tree, Brute Force - run all three and compare speed |
| 3 Distance Metrics | Cosine similarity, Euclidean distance, Manhattan distance |
| 16D Demo Vectors | 20 pre-loaded semantic vectors across 4 categories (CS, Math, Food, Sports) |
| 2D PCA Scatter Plot | Live visualization of semantic space |
| Real Document Embedding | Paste any text -> Ollama embeds it with nomic-embed-text (768D) |
| RAG Pipeline | Ask questions about your documents -> HNSW retrieves context -> local LLM answers |
| Full REST API | CRUD endpoints: insert, delete, search, benchmark, hnsw-info |

---

## Prerequisites (Windows)

You need:

1. Node.js 18+
2. Git
3. Ollama

### Install Node.js

Download from https://nodejs.org and install the LTS version.

Verify:

```powershell
node --version
npm --version
```

### Install Git

Download from https://git-scm.com/download/win and install default settings.

Verify:

```powershell
git --version
```

### Install Ollama + models

1. Install Ollama from https://ollama.com
2. Pull required models:

```powershell
ollama pull nomic-embed-text
ollama pull llama3.2
```

3. Verify:

```powershell
ollama list
```

---

## Setup

Clone and install dependencies:

```powershell
git clone https://github.com/YOUR_USERNAME/VectorDB.git
cd VectorDB
npm install
```

---

## Run

If Ollama is not already running in the tray:

```powershell
ollama serve
```

Start the JavaScript server:

```powershell
npm start
```

You should see:

```text
=== VectorDB Engine (JavaScript) ===
http://localhost:8080
20 demo vectors | 16 dims | HNSW+KD-Tree+BruteForce
Ollama: ONLINE
```

Open:

```text
http://localhost:8080
```

---

## REST API Reference

Base URL: http://localhost:8080

### Demo Vector Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /search?v=f1,f2,...&k=5&metric=cosine&algo=hnsw | K-NN search |
| POST | /insert | Insert a demo vector |
| DELETE | /delete/:id | Delete by ID |
| GET | /items | List all demo vectors |
| GET | /benchmark?v=...&k=5&metric=cosine | Compare all 3 algorithms |
| GET | /hnsw-info | HNSW graph structure and layer stats |
| GET | /stats | Database statistics |

### Document + RAG Endpoints

| Method | Endpoint | Body | Description |
|---|---|---|---|
| POST | /doc/insert | {"title":"...","text":"..."} | Embed and store document |
| GET | /doc/list | - | List all stored document chunks |
| DELETE | /doc/delete/:id | - | Delete document chunk |
| POST | /doc/search | {"question":"...","k":3} | Retrieval only |
| POST | /doc/ask | {"question":"...","k":3} | Full RAG: retrieve + generate |
| GET | /status | - | Ollama status and model info |

---

## Project Structure

```text
VectorDB/
|- server.js      JavaScript backend (HNSW, KD-Tree, BruteForce, REST API, RAG)
|- index.html     Frontend (PCA scatter plot, chat UI, benchmark)
|- package.json   Node scripts and dependencies
|- README.md      Project documentation
```

---

## Architecture

```text
BruteForce          O(N*d)      Exact baseline
KDTree              O(log N)    Exact axis-aligned partitioning
HNSW                O(log N)    Approximate graph search

VectorDB            Unified index over all 3 algorithms (16D demo vectors)
DocumentDB          HNSW index for Ollama embeddings (768D)
OllamaClient        HTTP client for /api/embeddings + /api/generate
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Ollama shows OFFLINE | Run ollama serve |
| Embedding takes long first time | Ollama may still be downloading model data |
| Port 8080 already in use | netstat -ano | findstr 8080 and kill conflicting process |
| LLM answer is slow | Use a smaller model like llama3.2:1b |

Switch generator model in server.js:

```js
this.genModel = "llama3.2:1b";
```

Then restart:

```powershell
npm start
```

---

## License

MIT

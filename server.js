const express = require("express");
const cors = require("cors");
const path = require("path");

const DIMS = 16;

function euclidean(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i += 1) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return Math.sqrt(s);
}

function cosine(a, b) {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i += 1) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  if (na < 1e-9 || nb < 1e-9) return 1;
  return 1 - dot / (Math.sqrt(na) * Math.sqrt(nb));
}

function manhattan(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i += 1) {
    s += Math.abs(a[i] - b[i]);
  }
  return s;
}

function getDistFn(metric) {
  if (metric === "cosine") return cosine;
  if (metric === "manhattan") return manhattan;
  return euclidean;
}

class BruteForce {
  constructor() {
    this.items = [];
  }

  insert(v) {
    this.items.push(v);
  }

  knn(q, k, distFn) {
    const r = this.items
      .map((item) => ({ d: distFn(q, item.emb), id: item.id }))
      .sort((a, b) => a.d - b.d);
    return r.slice(0, k);
  }

  remove(id) {
    this.items = this.items.filter((v) => v.id !== id);
  }
}

class KDNode {
  constructor(item) {
    this.item = item;
    this.left = null;
    this.right = null;
  }
}

class KDTree {
  constructor(dims) {
    this.root = null;
    this.dims = dims;
  }

  ins(node, item, depth) {
    if (!node) return new KDNode(item);
    const ax = depth % this.dims;
    if (item.emb[ax] < node.item.emb[ax]) node.left = this.ins(node.left, item, depth + 1);
    else node.right = this.ins(node.right, item, depth + 1);
    return node;
  }

  insert(item) {
    this.root = this.ins(this.root, item, 0);
  }

  knnRec(node, q, k, depth, distFn, best) {
    if (!node) return;

    const dn = distFn(q, node.item.emb);
    best.push({ d: dn, id: node.item.id });
    best.sort((a, b) => a.d - b.d);
    if (best.length > k) best.pop();

    const ax = depth % this.dims;
    const diff = q[ax] - node.item.emb[ax];
    const closer = diff < 0 ? node.left : node.right;
    const farther = diff < 0 ? node.right : node.left;

    this.knnRec(closer, q, k, depth + 1, distFn, best);

    const maxBest = best.length < k ? Infinity : best[best.length - 1].d;
    if (Math.abs(diff) < maxBest) {
      this.knnRec(farther, q, k, depth + 1, distFn, best);
    }
  }

  knn(q, k, distFn) {
    const best = [];
    this.knnRec(this.root, q, k, 0, distFn, best);
    return best;
  }

  rebuild(items) {
    this.root = null;
    for (const item of items) {
      this.insert(item);
    }
  }
}

class HNSW {
  constructor(M = 16, efBuild = 200) {
    this.G = new Map();
    this.M = M;
    this.M0 = 2 * M;
    this.efBuild = efBuild;
    this.mL = 1 / Math.log(M);
    this.topLayer = -1;
    this.entryPt = -1;
  }

  randLevel() {
    const u = Math.max(Math.random(), 1e-12);
    return Math.floor(-Math.log(u) * this.mL);
  }

  getNode(id) {
    return this.G.get(id);
  }

  searchLayer(q, ep, ef, lyr, distFn) {
    const visited = new Set();
    const cands = [];
    const found = [];

    const epNode = this.getNode(ep);
    if (!epNode) return [];

    const d0 = distFn(q, epNode.item.emb);
    visited.add(ep);
    cands.push({ d: d0, id: ep });
    found.push({ d: d0, id: ep });

    const pushCand = (arr, x, asc) => {
      arr.push(x);
      arr.sort((a, b) => (asc ? a.d - b.d : b.d - a.d));
    };

    while (cands.length > 0) {
      const current = cands.shift();
      const worstFound = found[0];
      if (found.length >= ef && current.d > worstFound.d) break;

      const currentNode = this.getNode(current.id);
      if (!currentNode || lyr >= currentNode.nbrs.length) continue;

      for (const nid of currentNode.nbrs[lyr]) {
        if (visited.has(nid) || !this.G.has(nid)) continue;
        visited.add(nid);
        const nd = distFn(q, this.getNode(nid).item.emb);

        if (found.length < ef || nd < found[0].d) {
          pushCand(cands, { d: nd, id: nid }, true);
          pushCand(found, { d: nd, id: nid }, false);
          if (found.length > ef) found.shift();
        }
      }
    }

    return found.sort((a, b) => a.d - b.d);
  }

  selectNbrs(cands, maxM) {
    return cands.slice(0, maxM).map((c) => c.id);
  }

  insert(item, distFn) {
    const id = item.id;
    const lvl = this.randLevel();
    this.G.set(id, { item, maxLyr: lvl, nbrs: Array.from({ length: lvl + 1 }, () => []) });

    if (this.entryPt === -1) {
      this.entryPt = id;
      this.topLayer = lvl;
      return;
    }

    let ep = this.entryPt;

    for (let lc = this.topLayer; lc > lvl; lc -= 1) {
      const epNode = this.getNode(ep);
      if (epNode && lc < epNode.nbrs.length) {
        const W = this.searchLayer(item.emb, ep, 1, lc, distFn);
        if (W.length > 0) ep = W[0].id;
      }
    }

    for (let lc = Math.min(this.topLayer, lvl); lc >= 0; lc -= 1) {
      const W = this.searchLayer(item.emb, ep, this.efBuild, lc, distFn);
      const maxM = lc === 0 ? this.M0 : this.M;
      const sel = this.selectNbrs(W, maxM);

      this.getNode(id).nbrs[lc] = sel;

      for (const nid of sel) {
        const nNode = this.getNode(nid);
        if (!nNode) continue;
        while (nNode.nbrs.length <= lc) nNode.nbrs.push([]);

        const conn = nNode.nbrs[lc];
        conn.push(id);

        if (conn.length > maxM) {
          const ds = conn
            .filter((c) => this.G.has(c))
            .map((c) => ({ d: distFn(nNode.item.emb, this.getNode(c).item.emb), id: c }))
            .sort((a, b) => a.d - b.d)
            .slice(0, maxM)
            .map((x) => x.id);
          nNode.nbrs[lc] = ds;
        }
      }

      if (W.length > 0) ep = W[0].id;
    }

    if (lvl > this.topLayer) {
      this.topLayer = lvl;
      this.entryPt = id;
    }
  }

  knn(q, k, ef, distFn) {
    if (this.entryPt === -1) return [];
    let ep = this.entryPt;

    for (let lc = this.topLayer; lc > 0; lc -= 1) {
      const epNode = this.getNode(ep);
      if (epNode && lc < epNode.nbrs.length) {
        const W = this.searchLayer(q, ep, 1, lc, distFn);
        if (W.length > 0) ep = W[0].id;
      }
    }

    return this.searchLayer(q, ep, Math.max(ef, k), 0, distFn).slice(0, k);
  }

  remove(id) {
    if (!this.G.has(id)) return;

    for (const [, node] of this.G.entries()) {
      node.nbrs = node.nbrs.map((layer) => layer.filter((nid) => nid !== id));
    }

    if (this.entryPt === id) {
      this.entryPt = -1;
      for (const nid of this.G.keys()) {
        if (nid !== id) {
          this.entryPt = nid;
          break;
        }
      }
    }

    this.G.delete(id);
  }

  getInfo() {
    const maxL = Math.max(this.topLayer + 1, 1);
    const nodesPerLayer = Array.from({ length: maxL }, () => 0);
    const edgesPerLayer = Array.from({ length: maxL }, () => 0);
    const nodes = [];
    const edges = [];

    for (const [id, node] of this.G.entries()) {
      nodes.push({ id, metadata: node.item.metadata, category: node.item.category, maxLyr: node.maxLyr });
      for (let lc = 0; lc <= node.maxLyr && lc < maxL; lc += 1) {
        nodesPerLayer[lc] += 1;
        if (lc < node.nbrs.length) {
          for (const nid of node.nbrs[lc]) {
            if (id < nid) {
              edgesPerLayer[lc] += 1;
              edges.push({ src: id, dst: nid, lyr: lc });
            }
          }
        }
      }
    }

    return {
      topLayer: this.topLayer,
      nodeCount: this.G.size,
      nodesPerLayer,
      edgesPerLayer,
      nodes,
      edges,
    };
  }

  size() {
    return this.G.size;
  }
}

class VectorDB {
  constructor(dims) {
    this.dims = dims;
    this.store = new Map();
    this.bf = new BruteForce();
    this.kdt = new KDTree(dims);
    this.hnsw = new HNSW(16, 200);
    this.nextId = 1;
  }

  insert(metadata, category, emb, distFn) {
    const item = { id: this.nextId, metadata, category, emb };
    this.nextId += 1;
    this.store.set(item.id, item);
    this.bf.insert(item);
    this.kdt.insert(item);
    this.hnsw.insert(item, distFn);
    return item.id;
  }

  remove(id) {
    if (!this.store.has(id)) return false;
    this.store.delete(id);
    this.bf.remove(id);
    this.hnsw.remove(id);
    this.kdt.rebuild(Array.from(this.store.values()));
    return true;
  }

  search(q, k, metric, algo) {
    const distFn = getDistFn(metric);
    const t0 = process.hrtime.bigint();

    let raw = [];
    if (algo === "bruteforce") raw = this.bf.knn(q, k, distFn);
    else if (algo === "kdtree") raw = this.kdt.knn(q, k, distFn);
    else raw = this.hnsw.knn(q, k, 50, distFn);

    const us = Number((process.hrtime.bigint() - t0) / 1000n);
    const hits = raw
      .filter((r) => this.store.has(r.id))
      .map((r) => {
        const s = this.store.get(r.id);
        return { id: s.id, metadata: s.metadata, category: s.category, embedding: s.emb, distance: r.d };
      });

    return { hits, us, algo, metric };
  }

  benchmark(q, k, metric) {
    const distFn = getDistFn(metric);
    const time = (fn) => {
      const t0 = process.hrtime.bigint();
      fn();
      return Number((process.hrtime.bigint() - t0) / 1000n);
    };

    return {
      bruteforceUs: time(() => this.bf.knn(q, k, distFn)),
      kdtreeUs: time(() => this.kdt.knn(q, k, distFn)),
      hnswUs: time(() => this.hnsw.knn(q, k, 50, distFn)),
      itemCount: this.store.size,
    };
  }

  all() {
    return Array.from(this.store.values()).map((v) => ({
      id: v.id,
      metadata: v.metadata,
      category: v.category,
      embedding: v.emb,
    }));
  }

  hnswInfo() {
    return this.hnsw.getInfo();
  }

  size() {
    return this.store.size;
  }
}

function chunkText(text, chunkWords = 250, overlapWords = 30) {
  const words = text.split(/\s+/).filter(Boolean);
  if (words.length === 0) return [];
  if (words.length <= chunkWords) return [text];

  const chunks = [];
  const step = chunkWords - overlapWords;
  for (let i = 0; i < words.length; i += step) {
    const end = Math.min(i + chunkWords, words.length);
    chunks.push(words.slice(i, end).join(" "));
    if (end === words.length) break;
  }
  return chunks;
}

class OllamaClient {
  constructor(host = "127.0.0.1", port = 11434) {
    this.host = host;
    this.port = port;
    this.base = `http://${host}:${port}`;
    this.embedModel = "nomic-embed-text";
    this.genModel = "llama3.2";
  }

  async isAvailable() {
    try {
      const res = await fetch(`${this.base}/api/tags`, { method: "GET" });
      return res.ok;
    } catch {
      return false;
    }
  }

  async embed(text) {
    try {
      const res = await fetch(`${this.base}/api/embeddings`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: this.embedModel, prompt: text }),
      });
      if (!res.ok) return [];
      const data = await res.json();
      return Array.isArray(data.embedding) ? data.embedding : [];
    } catch {
      return [];
    }
  }

  async generate(prompt) {
    try {
      const res = await fetch(`${this.base}/api/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: this.genModel, prompt, stream: false }),
      });
      if (!res.ok) return "ERROR: Ollama unavailable. Run: ollama serve";
      const data = await res.json();
      return data.response || "";
    } catch {
      return "ERROR: Ollama unavailable. Run: ollama serve";
    }
  }
}

class DocumentDB {
  constructor() {
    this.store = new Map();
    this.hnsw = new HNSW(16, 200);
    this.bf = new BruteForce();
    this.nextId = 1;
    this.dims = 0;
  }

  insert(title, text, emb) {
    if (this.dims === 0) this.dims = emb.length;
    const item = { id: this.nextId, title, text, emb };
    this.nextId += 1;
    this.store.set(item.id, item);
    const vi = { id: item.id, metadata: title, category: "doc", emb };
    this.hnsw.insert(vi, cosine);
    this.bf.insert(vi);
    return item.id;
  }

  search(q, k, maxDist = 0.7) {
    if (this.store.size === 0) return [];
    const raw = this.store.size < 10 ? this.bf.knn(q, k, cosine) : this.hnsw.knn(q, k, 50, cosine);
    return raw
      .filter((r) => this.store.has(r.id) && r.d <= maxDist)
      .map((r) => [r.d, this.store.get(r.id)]);
  }

  remove(id) {
    if (!this.store.has(id)) return false;
    this.store.delete(id);
    this.hnsw.remove(id);
    this.bf.remove(id);
    return true;
  }

  all() {
    return Array.from(this.store.values());
  }

  size() {
    return this.store.size;
  }

  getDims() {
    return this.dims;
  }
}

function parseVec(v) {
  if (!v) return [];
  return String(v)
    .split(",")
    .map((x) => Number.parseFloat(x))
    .filter((x) => Number.isFinite(x));
}

function loadDemo(db) {
  const dist = getDistFn("cosine");
  const rows = [
    ["Linked List: nodes connected by pointers", "cs", [0.9, 0.85, 0.72, 0.68, 0.12, 0.08, 0.15, 0.1, 0.05, 0.08, 0.06, 0.09, 0.07, 0.11, 0.08, 0.06]],
    ["Binary Search Tree: O(log n) search and insert", "cs", [0.88, 0.82, 0.78, 0.74, 0.15, 0.1, 0.08, 0.12, 0.06, 0.07, 0.08, 0.05, 0.09, 0.06, 0.07, 0.1]],
    ["Dynamic Programming: memoization overlapping subproblems", "cs", [0.82, 0.76, 0.88, 0.8, 0.2, 0.18, 0.12, 0.09, 0.07, 0.06, 0.08, 0.07, 0.08, 0.09, 0.06, 0.07]],
    ["Graph BFS and DFS: breadth and depth first traversal", "cs", [0.85, 0.8, 0.75, 0.82, 0.18, 0.14, 0.1, 0.08, 0.06, 0.09, 0.07, 0.06, 0.1, 0.08, 0.09, 0.07]],
    ["Hash Table: O(1) lookup with collision chaining", "cs", [0.87, 0.78, 0.7, 0.76, 0.13, 0.11, 0.09, 0.14, 0.08, 0.07, 0.06, 0.08, 0.07, 0.1, 0.08, 0.09]],
    ["Calculus: derivatives integrals and limits", "math", [0.12, 0.15, 0.18, 0.1, 0.91, 0.86, 0.78, 0.72, 0.08, 0.06, 0.07, 0.09, 0.07, 0.08, 0.06, 0.1]],
    ["Linear Algebra: matrices eigenvalues eigenvectors", "math", [0.2, 0.18, 0.15, 0.12, 0.88, 0.9, 0.82, 0.76, 0.09, 0.07, 0.08, 0.06, 0.1, 0.07, 0.08, 0.09]],
    ["Probability: distributions random variables Bayes theorem", "math", [0.15, 0.12, 0.2, 0.18, 0.84, 0.8, 0.88, 0.82, 0.07, 0.08, 0.06, 0.1, 0.09, 0.06, 0.09, 0.08]],
    ["Number Theory: primes modular arithmetic RSA cryptography", "math", [0.22, 0.16, 0.14, 0.2, 0.8, 0.85, 0.76, 0.9, 0.08, 0.09, 0.07, 0.06, 0.08, 0.1, 0.07, 0.06]],
    ["Combinatorics: permutations combinations generating functions", "math", [0.18, 0.2, 0.16, 0.14, 0.86, 0.78, 0.84, 0.8, 0.06, 0.07, 0.09, 0.08, 0.06, 0.09, 0.1, 0.07]],
    ["Neapolitan Pizza: wood-fired dough San Marzano tomatoes", "food", [0.08, 0.06, 0.09, 0.07, 0.07, 0.08, 0.06, 0.09, 0.9, 0.86, 0.78, 0.72, 0.08, 0.06, 0.09, 0.07]],
    ["Sushi: vinegared rice raw fish and nori rolls", "food", [0.06, 0.08, 0.07, 0.09, 0.09, 0.06, 0.08, 0.07, 0.86, 0.9, 0.82, 0.76, 0.07, 0.09, 0.06, 0.08]],
    ["Ramen: noodle soup with chashu pork and soft-boiled eggs", "food", [0.09, 0.07, 0.06, 0.08, 0.08, 0.09, 0.07, 0.06, 0.82, 0.78, 0.9, 0.84, 0.09, 0.07, 0.08, 0.06]],
    ["Tacos: corn tortillas with carnitas salsa and cilantro", "food", [0.07, 0.09, 0.08, 0.06, 0.06, 0.07, 0.09, 0.08, 0.78, 0.82, 0.86, 0.9, 0.06, 0.08, 0.07, 0.09]],
    ["Croissant: laminated pastry with buttery flaky layers", "food", [0.06, 0.07, 0.1, 0.09, 0.1, 0.06, 0.07, 0.1, 0.85, 0.8, 0.76, 0.82, 0.09, 0.07, 0.1, 0.06]],
    ["Basketball: fast-paced shooting dribbling slam dunks", "sports", [0.09, 0.07, 0.08, 0.1, 0.08, 0.09, 0.07, 0.06, 0.08, 0.07, 0.09, 0.06, 0.91, 0.85, 0.78, 0.72]],
    ["Football: tackles touchdowns field goals and strategy", "sports", [0.07, 0.09, 0.06, 0.08, 0.09, 0.07, 0.1, 0.08, 0.07, 0.09, 0.08, 0.07, 0.87, 0.89, 0.82, 0.76]],
    ["Tennis: racket volleys groundstrokes and Wimbledon serves", "sports", [0.08, 0.06, 0.09, 0.07, 0.07, 0.08, 0.06, 0.09, 0.09, 0.06, 0.07, 0.08, 0.83, 0.8, 0.88, 0.82]],
    ["Chess: openings endgames tactics strategic board game", "sports", [0.25, 0.2, 0.22, 0.18, 0.22, 0.18, 0.2, 0.15, 0.06, 0.08, 0.07, 0.09, 0.8, 0.84, 0.78, 0.9]],
    ["Swimming: butterfly freestyle backstroke Olympic competition", "sports", [0.06, 0.08, 0.07, 0.09, 0.08, 0.06, 0.09, 0.07, 0.1, 0.08, 0.06, 0.07, 0.85, 0.82, 0.86, 0.8]],
  ];

  for (const [metadata, category, emb] of rows) {
    db.insert(metadata, category, emb, dist);
  }
}

async function main() {
  const db = new VectorDB(DIMS);
  const docDB = new DocumentDB();
  const ollama = new OllamaClient();

  loadDemo(db);

  const app = express();
  app.use(cors());
  app.use(express.json({ limit: "20mb" }));
  app.use(express.static(__dirname));

  app.get("/search", (req, res) => {
    const q = parseVec(req.query.v);
    if (q.length !== DIMS) {
      res.status(400).json({ error: `need ${DIMS}D vector` });
      return;
    }

    const k = Number.parseInt(req.query.k, 10) || 5;
    const metric = req.query.metric || "cosine";
    const algo = req.query.algo || "hnsw";
    const out = db.search(q, k, metric, algo);

    res.json({
      results: out.hits,
      latencyUs: out.us,
      algo: out.algo,
      metric: out.metric,
    });
  });

  app.post("/insert", (req, res) => {
    const { metadata, category, embedding } = req.body || {};
    if (!metadata || !Array.isArray(embedding) || embedding.length !== DIMS) {
      res.status(400).json({ error: "invalid body" });
      return;
    }

    const id = db.insert(metadata, category || "cs", embedding.map(Number), getDistFn("cosine"));
    res.json({ id });
  });

  app.delete("/delete/:id", (req, res) => {
    const id = Number.parseInt(req.params.id, 10);
    res.json({ ok: db.remove(id) });
  });

  app.get("/items", (_req, res) => {
    res.json(db.all());
  });

  app.get("/benchmark", (req, res) => {
    const q = parseVec(req.query.v);
    if (q.length !== DIMS) {
      res.status(400).json({ error: `need ${DIMS}D vector` });
      return;
    }

    const k = Number.parseInt(req.query.k, 10) || 5;
    const metric = req.query.metric || "cosine";
    res.json(db.benchmark(q, k, metric));
  });

  app.get("/hnsw-info", (_req, res) => {
    res.json(db.hnswInfo());
  });

  app.post("/doc/insert", async (req, res) => {
    const { title, text } = req.body || {};
    if (!title || !text) {
      res.status(400).json({ error: "need title and text" });
      return;
    }

    const chunks = chunkText(text, 250, 30);
    const ids = [];

    for (let i = 0; i < chunks.length; i += 1) {
      const emb = await ollama.embed(chunks[i]);
      if (emb.length === 0) {
        res.status(503).json({
          error:
            "Ollama unavailable. Install from https://ollama.com then run: ollama pull nomic-embed-text && ollama pull llama3.2",
        });
        return;
      }

      const chunkTitle =
        chunks.length > 1 ? `${title} [${i + 1}/${chunks.length}]` : title;
      ids.push(docDB.insert(chunkTitle, chunks[i], emb));
    }

    res.json({ ids, chunks: chunks.length, dims: docDB.getDims() });
  });

  app.delete("/doc/delete/:id", (req, res) => {
    const id = Number.parseInt(req.params.id, 10);
    res.json({ ok: docDB.remove(id) });
  });

  app.get("/doc/list", (_req, res) => {
    const docs = docDB.all().map((d) => {
      const words = d.text.split(/\s+/).filter(Boolean).length;
      const preview = d.text.length > 120 ? `${d.text.slice(0, 120)}...` : d.text;
      return { id: d.id, title: d.title, preview, words };
    });
    res.json(docs);
  });

  app.post("/doc/search", async (req, res) => {
    const { question } = req.body || {};
    const k = Number.parseInt(req.body?.k, 10) || 3;
    if (!question) {
      res.status(400).json({ error: "need question" });
      return;
    }

    const qEmb = await ollama.embed(question);
    if (qEmb.length === 0) {
      res.status(503).json({ error: "Ollama unavailable" });
      return;
    }

    const hits = docDB.search(qEmb, k);
    res.json({
      contexts: hits.map(([distance, item]) => ({ id: item.id, title: item.title, distance })),
    });
  });

  app.post("/doc/ask", async (req, res) => {
    const { question } = req.body || {};
    const k = Number.parseInt(req.body?.k, 10) || 3;
    if (!question) {
      res.status(400).json({ error: "need question" });
      return;
    }

    const qEmb = await ollama.embed(question);
    if (qEmb.length === 0) {
      res.status(503).json({ error: "Ollama unavailable" });
      return;
    }

    const hits = docDB.search(qEmb, k);
    const context = hits
      .map(([_, item], idx) => `[${idx + 1}] ${item.title}:\n${item.text}\n`)
      .join("\n");

    const prompt =
      "You are a helpful assistant. Answer the user's question directly. " +
      "Use the provided context if it contains relevant information. " +
      "If it does not, use your own general knowledge. " +
      "IMPORTANT: Do not mention the 'context' or 'provided text'. " +
      "Just answer naturally.\n\n" +
      `Context:\n${context}\n` +
      `Question: ${question}\n\n` +
      "Answer:";

    const answer = await ollama.generate(prompt);

    res.json({
      answer,
      model: ollama.genModel,
      contexts: hits.map(([distance, item]) => ({
        id: item.id,
        title: item.title,
        text: item.text,
        distance,
      })),
      docCount: docDB.size(),
    });
  });

  app.get("/status", async (_req, res) => {
    const up = await ollama.isAvailable();
    res.json({
      ollamaAvailable: up,
      embedModel: ollama.embedModel,
      genModel: ollama.genModel,
      docCount: docDB.size(),
      docDims: docDB.getDims(),
      demoDims: DIMS,
      demoCount: db.size(),
    });
  });

  app.get("/stats", (_req, res) => {
    res.json({
      count: db.size(),
      dims: DIMS,
      algorithms: ["bruteforce", "kdtree", "hnsw"],
      metrics: ["euclidean", "cosine", "manhattan"],
    });
  });

  app.get("/", (_req, res) => {
    res.sendFile(path.join(__dirname, "index.html"));
  });

  const port = 8080;
  app.listen(port, async () => {
    const ollamaUp = await ollama.isAvailable();
    console.log("=== VectorDB Engine (JavaScript) ===");
    console.log("http://localhost:8080");
    console.log(`${db.size()} demo vectors | ${DIMS} dims | HNSW+KD-Tree+BruteForce`);
    console.log(`Ollama: ${ollamaUp ? "ONLINE" : "OFFLINE (install from ollama.com)"}`);
    if (ollamaUp) {
      console.log(`  embed model: ${ollama.embedModel}  gen model: ${ollama.genModel}`);
    }
  });
}

main();

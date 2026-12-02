'use strict';

const http = require('node:http');
const fs = require('node:fs/promises');
const path = require('node:path');
const { performance } = require('node:perf_hooks');

const DIMS = 16;
const ROOT = __dirname;
const EMBED_MODEL = process.env.OLLAMA_EMBED_MODEL || 'nomic-embed-text';
const GEN_MODEL = process.env.OLLAMA_GEN_MODEL || 'llama3.2';
const OLLAMA_URL = process.env.OLLAMA_URL || 'http://127.0.0.1:11434';

function distanceFunction(metric) {
  if (metric === 'cosine') {
    return (a, b) => {
      let dot = 0;
      let normA = 0;
      let normB = 0;
      for (let i = 0; i < a.length; i++) {
        dot += a[i] * b[i];
        normA += a[i] * a[i];
        normB += b[i] * b[i];
      }
      if (normA < 1e-9 || normB < 1e-9) return 1;
      return 1 - dot / (Math.sqrt(normA) * Math.sqrt(normB));
    };
  }
  if (metric === 'manhattan') {
    return (a, b) => a.reduce((sum, value, i) => sum + Math.abs(value - b[i]), 0);
  }
  return (a, b) => Math.sqrt(a.reduce((sum, value, i) => sum + (value - b[i]) ** 2, 0));
}

function compareHits(a, b) {
  return a.distance - b.distance || a.id - b.id;
}

class BruteForce {
  constructor() {
    this.items = [];
  }

  insert(item) {
    this.items.push(item);
  }

  remove(id) {
    this.items = this.items.filter((item) => item.id !== id);
  }

  knn(query, k, distance) {
    return this.items
      .map((item) => ({ id: item.id, distance: distance(query, item.embedding) }))
      .sort(compareHits)
      .slice(0, k);
  }
}

class KDTree {
  constructor(dims) {
    this.dims = dims;
    this.root = null;
  }

  insert(item) {
    const add = (node, depth) => {
      if (!node) return { item, left: null, right: null };
      const axis = depth % this.dims;
      if (item.embedding[axis] < node.item.embedding[axis]) node.left = add(node.left, depth + 1);
      else node.right = add(node.right, depth + 1);
      return node;
    };
    this.root = add(this.root, 0);
  }

  knn(query, k, distance) {
    const best = [];
    const visit = (node, depth) => {
      if (!node) return;
      const hit = { id: node.item.id, distance: distance(query, node.item.embedding) };
      best.push(hit);
      best.sort(compareHits);
      if (best.length > k) best.pop();

      const axis = depth % this.dims;
      const diff = query[axis] - node.item.embedding[axis];
      const near = diff < 0 ? node.left : node.right;
      const far = diff < 0 ? node.right : node.left;
      visit(near, depth + 1);
      if (best.length < k || Math.abs(diff) < best[best.length - 1].distance) {
        visit(far, depth + 1);
      }
    };
    visit(this.root, 0);
    return best;
  }

  rebuild(items) {
    this.root = null;
    for (const item of items) this.insert(item);
  }
}

class HNSW {
  constructor(m = 16, efBuild = 200) {
    this.m = m;
    this.m0 = 2 * m;
    this.efBuild = efBuild;
    this.ml = 1 / Math.log(m);
    this.graph = new Map();
    this.topLayer = -1;
    this.entryId = -1;
    this.randomState = 42;
  }

  random() {
    this.randomState = (Math.imul(this.randomState, 1664525) + 1013904223) >>> 0;
    return (this.randomState + 1) / 4294967297;
  }

  randomLevel() {
    return Math.floor(-Math.log(this.random()) * this.ml);
  }

  searchLayer(query, entryId, ef, layer, distance) {
    const entry = this.graph.get(entryId);
    if (!entry) return [];
    const first = { id: entryId, distance: distance(query, entry.item.embedding) };
    const candidates = [first];
    const found = [first];
    const visited = new Set([entryId]);

    while (candidates.length) {
      const current = candidates.shift();
      if (found.length >= ef && current.distance > found[found.length - 1].distance) break;
      const node = this.graph.get(current.id);
      if (!node || layer >= node.neighbors.length) continue;

      for (const id of node.neighbors[layer]) {
        if (visited.has(id)) continue;
        visited.add(id);
        const neighbor = this.graph.get(id);
        if (!neighbor) continue;
        const hit = { id, distance: distance(query, neighbor.item.embedding) };
        if (found.length < ef || compareHits(hit, found[found.length - 1]) < 0) {
          candidates.push(hit);
          candidates.sort(compareHits);
          found.push(hit);
          found.sort(compareHits);
          if (found.length > ef) found.pop();
        }
      }
    }
    return found;
  }

  insert(item, distance) {
    const level = this.randomLevel();
    this.graph.set(item.id, {
      item,
      maxLayer: level,
      neighbors: Array.from({ length: level + 1 }, () => [])
    });

    if (this.entryId === -1) {
      this.entryId = item.id;
      this.topLayer = level;
      return;
    }

    let entry = this.entryId;
    for (let layer = this.topLayer; layer > level; layer--) {
      if (layer < this.graph.get(entry).neighbors.length) {
        const nearest = this.searchLayer(item.embedding, entry, 1, layer, distance);
        if (nearest.length) entry = nearest[0].id;
      }
    }

    for (let layer = Math.min(this.topLayer, level); layer >= 0; layer--) {
      const candidates = this.searchLayer(item.embedding, entry, this.efBuild, layer, distance);
      const maxNeighbors = layer === 0 ? this.m0 : this.m;
      const selected = candidates.slice(0, maxNeighbors).map((hit) => hit.id);
      this.graph.get(item.id).neighbors[layer] = selected;

      for (const neighborId of selected) {
        const neighbor = this.graph.get(neighborId);
        if (!neighbor) continue;
        while (neighbor.neighbors.length <= layer) neighbor.neighbors.push([]);
        const connections = neighbor.neighbors[layer];
        connections.push(item.id);
        if (connections.length > maxNeighbors) {
          const closest = connections
            .filter((id) => this.graph.has(id))
            .map((id) => ({
              id,
              distance: distance(neighbor.item.embedding, this.graph.get(id).item.embedding)
            }))
            .sort(compareHits)
            .slice(0, maxNeighbors)
            .map((hit) => hit.id);
          neighbor.neighbors[layer] = closest;
        }
      }
      if (candidates.length) entry = candidates[0].id;
    }

    if (level > this.topLayer) {
      this.topLayer = level;
      this.entryId = item.id;
    }
  }

  knn(query, k, ef, distance) {
    if (this.entryId === -1) return [];
    let entry = this.entryId;
    for (let layer = this.topLayer; layer > 0; layer--) {
      if (layer < this.graph.get(entry).neighbors.length) {
        const nearest = this.searchLayer(query, entry, 1, layer, distance);
        if (nearest.length) entry = nearest[0].id;
      }
    }
    return this.searchLayer(query, entry, Math.max(ef, k), 0, distance).slice(0, k);
  }

  remove(id) {
    if (!this.graph.has(id)) return;
    for (const node of this.graph.values()) {
      node.neighbors = node.neighbors.map((neighbors) => neighbors.filter((neighborId) => neighborId !== id));
    }
    this.graph.delete(id);

    if (this.entryId === id) {
      const replacement = [...this.graph.values()].sort((a, b) => b.maxLayer - a.maxLayer)[0];
      this.entryId = replacement ? replacement.item.id : -1;
      this.topLayer = replacement ? replacement.maxLayer : -1;
    }
  }

  info() {
    const layerCount = Math.max(this.topLayer + 1, 1);
    const nodesPerLayer = Array(layerCount).fill(0);
    const edgesPerLayer = Array(layerCount).fill(0);
    const nodes = [];
    const edges = [];

    for (const [id, node] of this.graph) {
      nodes.push({
        id,
        metadata: node.item.metadata,
        category: node.item.category,
        maxLyr: node.maxLayer
      });
      for (let layer = 0; layer <= node.maxLayer && layer < layerCount; layer++) {
        nodesPerLayer[layer]++;
        for (const neighborId of node.neighbors[layer] || []) {
          if (id < neighborId) {
            edgesPerLayer[layer]++;
            edges.push({ src: id, dst: neighborId, lyr: layer });
          }
        }
      }
    }
    return {
      topLayer: this.topLayer,
      nodeCount: this.graph.size,
      nodesPerLayer,
      edgesPerLayer,
      nodes,
      edges
    };
  }
}

class VectorDB {
  constructor() {
    this.items = new Map();
    this.bruteForce = new BruteForce();
    this.kdTree = new KDTree(DIMS);
    this.hnsw = new HNSW();
    this.nextId = 1;
  }

  insert(metadata, category, embedding) {
    const item = { id: this.nextId++, metadata, category, embedding };
    this.items.set(item.id, item);
    this.bruteForce.insert(item);
    this.kdTree.insert(item);
    this.hnsw.insert(item, distanceFunction('cosine'));
    return item.id;
  }

  remove(id) {
    if (!this.items.has(id)) return false;
    this.items.delete(id);
    this.bruteForce.remove(id);
    this.hnsw.remove(id);
    this.kdTree.rebuild([...this.items.values()]);
    return true;
  }

  search(query, k, metric, algorithm) {
    const distance = distanceFunction(metric);
    const start = performance.now();
    let hits;
    if (algorithm === 'bruteforce') hits = this.bruteForce.knn(query, k, distance);
    else if (algorithm === 'kdtree') hits = this.kdTree.knn(query, k, distance);
    else hits = this.hnsw.knn(query, k, 50, distance);
    const latencyUs = Math.round((performance.now() - start) * 1000);
    return {
      results: hits
        .filter((hit) => this.items.has(hit.id))
        .map((hit) => ({
          ...this.items.get(hit.id),
          distance: Number(hit.distance.toFixed(6))
        })),
      latencyUs,
      algo: algorithm,
      metric
    };
  }

  benchmark(query, k, metric) {
    const distance = distanceFunction(metric);
    const time = (operation) => {
      const start = performance.now();
      operation();
      return Math.round((performance.now() - start) * 1000);
    };
    return {
      bruteforceUs: time(() => this.bruteForce.knn(query, k, distance)),
      kdtreeUs: time(() => this.kdTree.knn(query, k, distance)),
      hnswUs: time(() => this.hnsw.knn(query, k, 50, distance)),
      itemCount: this.items.size
    };
  }
}

class DocumentDB {
  constructor() {
    this.items = new Map();
    this.hnsw = new HNSW();
    this.bruteForce = new BruteForce();
    this.nextId = 1;
    this.dims = 0;
  }

  insert(title, text, embedding) {
    if (!this.dims) this.dims = embedding.length;
    const item = { id: this.nextId++, title, text, embedding };
    this.items.set(item.id, item);
    const vector = { id: item.id, metadata: title, category: 'doc', embedding };
    this.hnsw.insert(vector, distanceFunction('cosine'));
    this.bruteForce.insert(vector);
    return item.id;
  }

  search(query, k, maxDistance = 0.7) {
    if (!this.items.size || query.length !== this.dims) return [];
    const distance = distanceFunction('cosine');
    const hits = this.items.size < 10
      ? this.bruteForce.knn(query, k, distance)
      : this.hnsw.knn(query, k, 50, distance);
    return hits
      .filter((hit) => this.items.has(hit.id) && hit.distance <= maxDistance)
      .map((hit) => ({ distance: hit.distance, item: this.items.get(hit.id) }));
  }

  remove(id) {
    if (!this.items.has(id)) return false;
    this.items.delete(id);
    this.bruteForce.remove(id);
    this.hnsw.remove(id);
    return true;
  }
}

const db = new VectorDB();
const docDB = new DocumentDB();

function loadDemo() {
  const vectors = [
    ['Linked List: nodes connected by pointers', 'cs', [0.90,0.85,0.72,0.68,0.12,0.08,0.15,0.10,0.05,0.08,0.06,0.09,0.07,0.11,0.08,0.06]],
    ['Binary Search Tree: O(log n) search and insert', 'cs', [0.88,0.82,0.78,0.74,0.15,0.10,0.08,0.12,0.06,0.07,0.08,0.05,0.09,0.06,0.07,0.10]],
    ['Dynamic Programming: memoization overlapping subproblems', 'cs', [0.82,0.76,0.88,0.80,0.20,0.18,0.12,0.09,0.07,0.06,0.08,0.07,0.08,0.09,0.06,0.07]],
    ['Graph BFS and DFS: breadth and depth first traversal', 'cs', [0.85,0.80,0.75,0.82,0.18,0.14,0.10,0.08,0.06,0.09,0.07,0.06,0.10,0.08,0.09,0.07]],
    ['Hash Table: O(1) lookup with collision chaining', 'cs', [0.87,0.78,0.70,0.76,0.13,0.11,0.09,0.14,0.08,0.07,0.06,0.08,0.07,0.10,0.08,0.09]],
    ['Calculus: derivatives integrals and limits', 'math', [0.12,0.15,0.18,0.10,0.91,0.86,0.78,0.72,0.08,0.06,0.07,0.09,0.07,0.08,0.06,0.10]],
    ['Linear Algebra: matrices eigenvalues eigenvectors', 'math', [0.20,0.18,0.15,0.12,0.88,0.90,0.82,0.76,0.09,0.07,0.08,0.06,0.10,0.07,0.08,0.09]],
    ['Probability: distributions random variables Bayes theorem', 'math', [0.15,0.12,0.20,0.18,0.84,0.80,0.88,0.82,0.07,0.08,0.06,0.10,0.09,0.06,0.09,0.08]],
    ['Number Theory: primes modular arithmetic RSA cryptography', 'math', [0.22,0.16,0.14,0.20,0.80,0.85,0.76,0.90,0.08,0.09,0.07,0.06,0.08,0.10,0.07,0.06]],
    ['Combinatorics: permutations combinations generating functions', 'math', [0.18,0.20,0.16,0.14,0.86,0.78,0.84,0.80,0.06,0.07,0.09,0.08,0.06,0.09,0.10,0.07]],
    ['Neapolitan Pizza: wood-fired dough San Marzano tomatoes', 'food', [0.08,0.06,0.09,0.07,0.07,0.08,0.06,0.09,0.90,0.86,0.78,0.72,0.08,0.06,0.09,0.07]],
    ['Sushi: vinegared rice raw fish and nori rolls', 'food', [0.06,0.08,0.07,0.09,0.09,0.06,0.08,0.07,0.86,0.90,0.82,0.76,0.07,0.09,0.06,0.08]],
    ['Ramen: noodle soup with chashu pork and soft-boiled eggs', 'food', [0.09,0.07,0.06,0.08,0.08,0.09,0.07,0.06,0.82,0.78,0.90,0.84,0.09,0.07,0.08,0.06]],
    ['Tacos: corn tortillas with carnitas salsa and cilantro', 'food', [0.07,0.09,0.08,0.06,0.06,0.07,0.09,0.08,0.78,0.82,0.86,0.90,0.06,0.08,0.07,0.09]],
    ['Croissant: laminated pastry with buttery flaky layers', 'food', [0.06,0.07,0.10,0.09,0.10,0.06,0.07,0.10,0.85,0.80,0.76,0.82,0.09,0.07,0.10,0.06]],
    ['Basketball: fast-paced shooting dribbling slam dunks', 'sports', [0.09,0.07,0.08,0.10,0.08,0.09,0.07,0.06,0.08,0.07,0.09,0.06,0.91,0.85,0.78,0.72]],
    ['Football: tackles touchdowns field goals and strategy', 'sports', [0.07,0.09,0.06,0.08,0.09,0.07,0.10,0.08,0.07,0.09,0.08,0.07,0.87,0.89,0.82,0.76]],
    ['Tennis: racket volleys groundstrokes and Wimbledon serves', 'sports', [0.08,0.06,0.09,0.07,0.07,0.08,0.06,0.09,0.09,0.06,0.07,0.08,0.83,0.80,0.88,0.82]],
    ['Chess: openings endgames tactics strategic board game', 'sports', [0.25,0.20,0.22,0.18,0.22,0.18,0.20,0.15,0.06,0.08,0.07,0.09,0.80,0.84,0.78,0.90]],
    ['Swimming: butterfly freestyle backstroke Olympic competition', 'sports', [0.06,0.08,0.07,0.09,0.08,0.06,0.09,0.07,0.10,0.08,0.06,0.07,0.85,0.82,0.86,0.80]]
  ];
  for (const [metadata, category, embedding] of vectors) db.insert(metadata, category, embedding);
}

function chunkText(text, chunkWords = 250, overlapWords = 30) {
  const words = text.trim().split(/\s+/).filter(Boolean);
  if (!words.length) return [];
  if (words.length <= chunkWords) return [text];
  const chunks = [];
  const step = chunkWords - overlapWords;
  for (let start = 0; start < words.length; start += step) {
    const end = Math.min(start + chunkWords, words.length);
    chunks.push(words.slice(start, end).join(' '));
    if (end === words.length) break;
  }
  return chunks;
}

async function fetchWithTimeout(url, options = {}, timeoutMs = 30000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  timer.unref?.();
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

async function ollamaAvailable() {
  try {
    const response = await fetchWithTimeout(`${OLLAMA_URL}/api/tags`, {}, 2000);
    return response.ok;
  } catch {
    return false;
  }
}

async function embedText(text) {
  try {
    const response = await fetchWithTimeout(`${OLLAMA_URL}/api/embeddings`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: EMBED_MODEL, prompt: text })
    });
    if (!response.ok) return [];
    const result = await response.json();
    const embedding = result.embedding || result.embeddings?.[0];
    return Array.isArray(embedding) && embedding.every(Number.isFinite) ? embedding : [];
  } catch {
    return [];
  }
}

async function generateText(prompt) {
  try {
    const response = await fetchWithTimeout(`${OLLAMA_URL}/api/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: GEN_MODEL, prompt, stream: false })
    }, 180000);
    if (!response.ok) return 'ERROR: Ollama unavailable. Run: ollama serve';
    const result = await response.json();
    return typeof result.response === 'string' ? result.response : '';
  } catch {
    return 'ERROR: Ollama unavailable. Run: ollama serve';
  }
}

class HttpError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

function sendJson(response, status, value) {
  response.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8' });
  response.end(JSON.stringify(value));
}

async function readJson(request) {
  const chunks = [];
  let length = 0;
  for await (const chunk of request) {
    length += chunk.length;
    if (length > 5 * 1024 * 1024) throw new HttpError(413, 'request body too large');
    chunks.push(chunk);
  }
  try {
    return JSON.parse(Buffer.concat(chunks).toString('utf8'));
  } catch {
    throw new HttpError(400, 'invalid JSON body');
  }
}

function queryVector(value) {
  const vector = (value || '').split(',').map((part) => Number(part));
  if (vector.length !== DIMS || !vector.every(Number.isFinite)) {
    throw new HttpError(400, `need ${DIMS}D vector`);
  }
  return vector;
}

function positiveInt(value, fallback, maximum = 1000) {
  const parsed = Number.parseInt(value, 10);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.max(1, Math.min(parsed, maximum));
}

async function handleRequest(request, response) {
  response.setHeader('Access-Control-Allow-Origin', '*');
  response.setHeader('Access-Control-Allow-Methods', 'GET, POST, DELETE, OPTIONS');
  response.setHeader('Access-Control-Allow-Headers', 'Content-Type');

  if (request.method === 'OPTIONS') {
    response.writeHead(204);
    response.end();
    return;
  }

  const url = new URL(request.url, 'http://localhost');
  const route = `${request.method} ${url.pathname}`;

  try {
    if (route === 'GET /') {
      try {
        const html = await fs.readFile(path.join(ROOT, 'index.html'));
        response.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
        response.end(html);
      } catch {
        throw new HttpError(404, 'index.html not found');
      }
      return;
    }

    if (route === 'GET /items') {
      sendJson(response, 200, [...db.items.values()].map((item) => ({
        ...item,
        embedding: item.embedding.map((value) => Number(value.toFixed(4)))
      })));
      return;
    }

    if (route === 'GET /search') {
      const query = queryVector(url.searchParams.get('v'));
      const k = positiveInt(url.searchParams.get('k'), 5);
      const metric = url.searchParams.get('metric') || 'cosine';
      const algorithm = url.searchParams.get('algo') || 'hnsw';
      sendJson(response, 200, db.search(query, k, metric, algorithm));
      return;
    }

    if (route === 'POST /insert') {
      const body = await readJson(request);
      if (typeof body.metadata !== 'string' || !body.metadata.trim() ||
          typeof body.category !== 'string' || !Array.isArray(body.embedding) ||
          body.embedding.length !== DIMS || !body.embedding.every(Number.isFinite)) {
        throw new HttpError(400, 'invalid body');
      }
      sendJson(response, 200, {
        id: db.insert(body.metadata, body.category, body.embedding)
      });
      return;
    }

    const deleteVector = route.match(/^DELETE \/delete\/(\d+)$/);
    if (deleteVector) {
      sendJson(response, 200, { ok: db.remove(Number(deleteVector[1])) });
      return;
    }

    if (route === 'GET /benchmark') {
      const query = queryVector(url.searchParams.get('v'));
      const k = positiveInt(url.searchParams.get('k'), 5);
      const metric = url.searchParams.get('metric') || 'cosine';
      sendJson(response, 200, db.benchmark(query, k, metric));
      return;
    }

    if (route === 'GET /hnsw-info') {
      sendJson(response, 200, db.hnsw.info());
      return;
    }

    if (route === 'POST /doc/insert') {
      const body = await readJson(request);
      if (typeof body.title !== 'string' || !body.title.trim() ||
          typeof body.text !== 'string' || !body.text.trim()) {
        throw new HttpError(400, 'need title and text');
      }
      const chunks = chunkText(body.text);
      const ids = [];
      for (let index = 0; index < chunks.length; index++) {
        const embedding = await embedText(chunks[index]);
        if (!embedding.length) {
          throw new HttpError(503, 'Ollama unavailable. Install from https://ollama.com then run: ollama pull nomic-embed-text && ollama pull llama3.2');
        }
        if (docDB.dims && embedding.length !== docDB.dims) {
          throw new HttpError(502, 'embedding dimensions do not match stored documents');
        }
        const title = chunks.length > 1
          ? `${body.title} [${index + 1}/${chunks.length}]`
          : body.title;
        ids.push(docDB.insert(title, chunks[index], embedding));
      }
      sendJson(response, 200, { ids, chunks: chunks.length, dims: docDB.dims });
      return;
    }

    const deleteDocument = route.match(/^DELETE \/doc\/delete\/(\d+)$/);
    if (deleteDocument) {
      sendJson(response, 200, { ok: docDB.remove(Number(deleteDocument[1])) });
      return;
    }

    if (route === 'GET /doc/list') {
      sendJson(response, 200, [...docDB.items.values()].map((item) => ({
        id: item.id,
        title: item.title,
        preview: item.text.length > 120 ? `${item.text.slice(0, 120)}…` : item.text,
        words: item.text.trim().split(/\s+/).filter(Boolean).length
      })));
      return;
    }

    if (route === 'POST /doc/search' || route === 'POST /doc/ask') {
      const body = await readJson(request);
      if (typeof body.question !== 'string' || !body.question.trim()) {
        throw new HttpError(400, 'need question');
      }
      const k = positiveInt(body.k, 3, 100);
      const embedding = await embedText(body.question);
      if (!embedding.length) throw new HttpError(503, 'Ollama unavailable');
      const hits = docDB.search(embedding, k);

      if (route === 'POST /doc/search') {
        sendJson(response, 200, {
          contexts: hits.map(({ item, distance }) => ({
            id: item.id,
            title: item.title,
            distance: Number(distance.toFixed(4))
          }))
        });
        return;
      }

      const context = hits.map(({ item }, index) =>
        `[${index + 1}] ${item.title}:\n${item.text}\n\n`).join('');
      const prompt = `You are a helpful assistant. Answer the user's question directly. Use the provided context if it contains relevant information. If it doesn't, just use your own general knowledge. IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like 'the context doesn't mention'. Just answer the question naturally.\n\nContext:\n${context}Question: ${body.question}\n\nAnswer:`;
      const answer = await generateText(prompt);
      sendJson(response, 200, {
        answer,
        model: GEN_MODEL,
        contexts: hits.map(({ item, distance }) => ({
          id: item.id,
          title: item.title,
          text: item.text,
          distance: Number(distance.toFixed(4))
        })),
        docCount: docDB.items.size
      });
      return;
    }

    if (route === 'GET /status') {
      sendJson(response, 200, {
        ollamaAvailable: await ollamaAvailable(),
        embedModel: EMBED_MODEL,
        genModel: GEN_MODEL,
        docCount: docDB.items.size,
        docDims: docDB.dims,
        demoDims: DIMS,
        demoCount: db.items.size
      });
      return;
    }

    if (route === 'GET /stats') {
      sendJson(response, 200, {
        count: db.items.size,
        dims: DIMS,
        algorithms: ['bruteforce', 'kdtree', 'hnsw'],
        metrics: ['euclidean', 'cosine', 'manhattan']
      });
      return;
    }

    sendJson(response, 404, { error: 'not found' });
  } catch (error) {
    if (response.headersSent) {
      response.destroy(error);
      return;
    }
    const status = error instanceof HttpError ? error.status : 500;
    if (status >= 500) console.error(error);
    sendJson(response, status, { error: error.message || 'internal server error' });
  }
}

function createServer() {
  return http.createServer((request, response) => {
    void handleRequest(request, response);
  });
}

if (require.main === module) {
  loadDemo();
  const port = positiveInt(process.env.PORT, 8080, 65535);
  const host = process.env.HOST || '0.0.0.0';
  const server = createServer();
  server.on('error', (error) => {
    console.error(`Unable to start VectorDB on ${host}:${port}: ${error.message}`);
    process.exitCode = 1;
  });
  server.listen(port, host, () => {
    console.log('=== VectorDB Engine (Node.js) ===');
    console.log(`http://localhost:${port}`);
    console.log(`${db.items.size} demo vectors | ${DIMS} dims | HNSW+KD-Tree+BruteForce`);
    console.log(`Ollama: ${OLLAMA_URL} (${EMBED_MODEL}, ${GEN_MODEL})`);
  });
}

module.exports = { createServer, db, docDB, loadDemo };

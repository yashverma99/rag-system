'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const { DIMS, db } = require('../models/vector-db');
const { docDB } = require('../models/document-db');
const { EMBED_MODEL, GEN_MODEL, OLLAMA_URL, chunkText, embedText, generateText, ollamaAvailable } = require('../services/ollama');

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
        const html = await fs.readFile(path.join(__dirname, '..', 'views', 'index.html'));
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


module.exports = { handleRequest };

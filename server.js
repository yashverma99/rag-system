'use strict';

const http = require('node:http');
const { handleRequest } = require('./controllers/api-controller');
const { DIMS, db, loadDemo } = require('./models/vector-db');
const { docDB } = require('./models/document-db');
const { EMBED_MODEL, GEN_MODEL, OLLAMA_URL } = require('./services/ollama');

function positiveInt(value, fallback, maximum = 1000) {
  const parsed = Number.parseInt(value, 10);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.max(1, Math.min(parsed, maximum));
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

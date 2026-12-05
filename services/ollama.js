'use strict';

const EMBED_MODEL = process.env.OLLAMA_EMBED_MODEL || 'nomic-embed-text';
const GEN_MODEL = process.env.OLLAMA_GEN_MODEL || 'llama3.2';
const OLLAMA_URL = process.env.OLLAMA_URL || 'http://127.0.0.1:11434';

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

module.exports = { EMBED_MODEL, GEN_MODEL, OLLAMA_URL, chunkText, embedText, generateText, ollamaAvailable };

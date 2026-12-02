'use strict';

const assert = require('node:assert/strict');
const { after, before, test } = require('node:test');
const { createServer, loadDemo } = require('../server');

const server = createServer();
let baseUrl;

before(async () => {
  loadDemo();
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  baseUrl = `http://127.0.0.1:${server.address().port}`;
});

after(async () => {
  await new Promise((resolve, reject) => {
    server.close((error) => error ? reject(error) : resolve());
  });
});

test('serves the UI and exposes working vector search APIs', async (t) => {
  await t.test('serves the application page', async () => {
    const response = await fetch(`${baseUrl}/`);
    assert.equal(response.status, 200);
    assert.match(await response.text(), /<h1>VectorDB<\/h1>/);
  });

  await t.test('lists the 20 demo vectors', async () => {
    const response = await fetch(`${baseUrl}/items`);
    const items = await response.json();
    assert.equal(response.status, 200);
    assert.equal(items.length, 20);
    assert.equal(items[0].embedding.length, 16);
  });

  await t.test('searches with each supported algorithm', async () => {
    const vectors = (await (await fetch(`${baseUrl}/items`)).json());
    const query = vectors[0].embedding.join(',');
    for (const algorithm of ['hnsw', 'kdtree', 'bruteforce']) {
      const response = await fetch(
        `${baseUrl}/search?v=${query}&k=3&metric=cosine&algo=${algorithm}`
      );
      const result = await response.json();
      assert.equal(response.status, 200);
      assert.equal(result.algo, algorithm);
      assert.equal(result.results.length, 3);
      assert.ok(result.results.every((hit) => Number.isFinite(hit.distance)));
    }
  });

  await t.test('rejects vectors with the wrong dimensions', async () => {
    const response = await fetch(`${baseUrl}/search?v=1,2,3`);
    assert.equal(response.status, 400);
    assert.match((await response.json()).error, /16D vector/);
  });

  await t.test('exposes stats and an empty document list', async () => {
    const [statsResponse, docsResponse] = await Promise.all([
      fetch(`${baseUrl}/stats`),
      fetch(`${baseUrl}/doc/list`)
    ]);
    const stats = await statsResponse.json();
    assert.deepEqual(stats.algorithms, ['bruteforce', 'kdtree', 'hnsw']);
    assert.equal(stats.count, 20);
    assert.deepEqual(await docsResponse.json(), []);
  });

  await t.test('inserts and deletes a vector', async () => {
    const insertResponse = await fetch(`${baseUrl}/insert`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        metadata: 'Test vector',
        category: 'cs',
        embedding: Array(16).fill(0.25)
      })
    });
    const { id } = await insertResponse.json();
    assert.equal(insertResponse.status, 200);
    assert.ok(id > 0);

    const deleteResponse = await fetch(`${baseUrl}/delete/${id}`, { method: 'DELETE' });
    assert.deepEqual(await deleteResponse.json(), { ok: true });
  });

  await t.test('reports graph and benchmark details', async () => {
    const [graphResponse, benchmarkResponse] = await Promise.all([
      fetch(`${baseUrl}/hnsw-info`),
      fetch(`${baseUrl}/benchmark?v=${Array(16).fill(0.1).join(',')}&k=5`)
    ]);
    const graph = await graphResponse.json();
    const benchmark = await benchmarkResponse.json();
    assert.equal(graph.nodeCount, 20);
    assert.equal(graph.nodesPerLayer[0], 20);
    assert.ok(Number.isFinite(benchmark.hnswUs));
    assert.equal(benchmark.itemCount, 20);
  });
});

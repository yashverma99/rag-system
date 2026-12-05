'use strict';

const { BruteForce, HNSW, distanceFunction } = require('./vector-db');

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


const docDB = new DocumentDB();

module.exports = { DocumentDB, docDB };

'use strict';

const { handleRequest } = require('../controllers/api-controller');
const { loadDemo } = require('../models/vector-db');

loadDemo();

module.exports = async function handler(request, response) {
  const url = new URL(request.url, 'http://localhost');
  const route = url.searchParams.get('route');

  if (route !== null) {
    url.searchParams.delete('route');
    request.url = `/${route}${url.search ? url.search : ''}`;
  } else if (url.pathname === '/api/index') {
    request.url = `/${url.searchParams.toString() ? `?${url.searchParams}` : ''}`;
  }

  return handleRequest(request, response);
};

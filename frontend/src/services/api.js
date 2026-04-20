import axios from 'axios';

const API_BASE_URL = '';

export async function generateWithSeeds(config) {
  const response = await axios.post(`${API_BASE_URL}/api/generate`, {
    prompt: config.prompt,
    seeds: config.seeds,
    max_new_tokens: config.max_new_tokens,
    temperature: config.temperature,
    top_k: config.top_k,
  });
  return response.data;
}

export async function getDefaultSeeds() {
  const response = await axios.get(`${API_BASE_URL}/api/default-seeds`);
  return response.data;
}

export async function healthCheck() {
  const response = await axios.get(`${API_BASE_URL}/health`);
  return response.data;
}

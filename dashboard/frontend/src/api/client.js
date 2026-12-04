import axios from 'axios'

// Keep local development independent from the deployed API. Vercel builds do
// not have access to localhost, so use the Render service as the safe
// production fallback when VITE_API_BASE_URL was not configured.
const DEFAULT_API_BASE_URL = import.meta.env.PROD
  ? 'https://finguard-api-31r7.onrender.com'
  : 'http://127.0.0.1:8001'
const configuredBaseUrl = import.meta.env.VITE_API_BASE_URL?.trim()

export const apiClient = axios.create({
  baseURL: (configuredBaseUrl || DEFAULT_API_BASE_URL).replace(/\/$/, ''),
})

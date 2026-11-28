import axios from 'axios'

// 8000 is commonly reserved by another local service in this workspace.
// Override with VITE_API_BASE_URL when deploying or using a different port.
const DEFAULT_API_BASE_URL = 'http://127.0.0.1:8001'
const configuredBaseUrl = import.meta.env.VITE_API_BASE_URL?.trim()

export const apiClient = axios.create({
  baseURL: (configuredBaseUrl || DEFAULT_API_BASE_URL).replace(/\/$/, ''),
})

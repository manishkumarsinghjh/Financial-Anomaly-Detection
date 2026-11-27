import axios from 'axios'

const DEFAULT_API_BASE_URL = 'http://127.0.0.1:8000'
const configuredBaseUrl = import.meta.env.VITE_API_BASE_URL?.trim()

export const apiClient = axios.create({
  baseURL: (configuredBaseUrl || DEFAULT_API_BASE_URL).replace(/\/$/, ''),
})

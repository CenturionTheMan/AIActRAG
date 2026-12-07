import { svelte } from '@sveltejs/vite-plugin-svelte'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [svelte()],
  server: { proxy: { '/ask_llm': 'http://localhost:8000', '/quota': 'http://localhost:8000' } },
})

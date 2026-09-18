import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    // The dashboard talks to the API through this proxy in development, so the
    // browser never makes a cross-origin request and no CORS surprises appear
    // late. In production set VITE_API_BASE to the deployed API instead.
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: 'dist',
    sourcemap: true,
    // The Timeline and Network views are lazy-imported in App.tsx, so Rollup
    // already splits recharts and d3-force into their own chunks. Declaring
    // manualChunks on top of that only fights the automatic splitting.
  },
})

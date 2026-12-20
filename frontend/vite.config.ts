import react from '@vitejs/plugin-react';
import { defineConfig } from 'vitest/config';

// The development server forwards these paths to the API, so the browser sees a single origin.
const API_TARGET = process.env.CCRD_API_URL ?? 'http://localhost:8000';

export default defineConfig({
  plugins: [react()],
  server: {
    port: 3000,
    proxy: Object.fromEntries(
      ['/api', '/docs', '/openapi.json'].map((path) => [path, { target: API_TARGET }]),
    ),
  },
  test: {
    environment: 'jsdom',
    setupFiles: './src/test/setup.ts',
    restoreMocks: true,
    unstubGlobals: true,
  },
});

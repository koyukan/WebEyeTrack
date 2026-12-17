import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { copyFileSync } from 'fs'
import { resolve } from 'path'

// https://vite.dev/config/
export default defineConfig({
  plugins: [
    react(),
    {
      name: 'copy-worker',
      buildStart() {
        try {
          // The worker and the license notice its first line points to
          for (const file of ['webeyetrack.worker.js', 'webeyetrack.worker.js.LICENSE.txt']) {
            copyFileSync(resolve(__dirname, '../../dist', file), resolve(__dirname, 'public', file))
          }
          console.log('✅ Copied webeyetrack.worker.js and its license notice to public/')
        } catch (err) {
          console.warn('⚠️  Could not copy worker file:', err)
        }
      }
    }
  ],
  optimizeDeps: {
    exclude: ['webeyetrack']
  }
})

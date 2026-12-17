import { defineConfig, type Plugin } from 'vite'
import react from '@vitejs/plugin-react'
import { copyFileSync, mkdirSync } from 'fs'
import { resolve } from 'path'

// The library's dist/ must be built first (npm run build in js/).
const libDir = resolve(__dirname, '../..')
const publicDir = resolve(__dirname, 'public')

// Serve the worker and MediaPipe's WASM from this site, so the WASM always
// matches the MediaPipe version bundled into the worker and nothing loads
// from a CDN at start-up except the face model.
function copyRuntimeFiles(): Plugin {
  return {
    name: 'copy-webeyetrack-runtime',
    buildStart() {
      for (const file of ['webeyetrack.worker.js', 'webeyetrack.worker.js.LICENSE.txt']) {
        copyFileSync(resolve(libDir, 'dist', file), resolve(publicDir, file))
      }
      const wasmSrc = resolve(libDir, 'node_modules/@mediapipe/tasks-vision/wasm')
      const wasmDest = resolve(publicDir, 'mediapipe')
      mkdirSync(wasmDest, { recursive: true })
      for (const file of [
        'vision_wasm_internal.js',
        'vision_wasm_internal.wasm',
        'vision_wasm_nosimd_internal.js',
        'vision_wasm_nosimd_internal.wasm',
      ]) {
        copyFileSync(resolve(wasmSrc, file), resolve(wasmDest, file))
      }
    },
  }
}

export default defineConfig({
  plugins: [react(), copyRuntimeFiles()],
  optimizeDeps: { exclude: ['webeyetrack'] },
})

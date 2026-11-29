import react from '@vitejs/plugin-react'
import { defineConfig, loadEnv } from 'vite'
import mockGemini from './mockGemini.js'

// https://vite.dev/config/
export default defineConfig(({ mode }) => {
  // 목업 모드용 Gemini 키는 저장소 루트 .env에서 읽는다 (VITE_ 접두사가 없어 브라우저로 나가지 않음)
  const rootEnv = loadEnv(mode, '..', '')
  return {
    plugins: [react(), mockGemini(rootEnv)],
  }
})

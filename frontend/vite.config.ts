import { defineConfig } from 'vite'

// Vite 配置：后端 API 代理 + WebSocket 支持
// Live2D 模型放在 frontend/public/models/ 下，Vite 默认会把 public/ 作为静态资源根目录
export default defineConfig({
  server: {
    port: 5173,
    // 将前端请求代理到后端 FastAPI 服务
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        // SSE 流式响应（/api/chat/stream）需要禁用超时和缓冲
        timeout: 0,
        proxyTimeout: 0,
      },
      '/ws': {
        target: 'ws://127.0.0.1:8000',
        ws: true,
        changeOrigin: true,
      },
    },
  },
  // 允许加载 Live2D 模型文件类型
  assetsInclude: ['**/*.model3.json', '**/*.moc3', '**/*.physics3.json'],
})

import { defineConfig } from "vite"
import react from "@vitejs/plugin-react"
import tailwindcss from "@tailwindcss/vite"
import path from "path"

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
      "@shared": path.resolve(__dirname, "./src/shared"),
    },
  },
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://localhost:8000",
        changeOrigin: true,
      },
    },
  },
  build: {
    rolldownOptions: {
      output: {
        codeSplitting: {
          groups: [
            {
              name: "react-vendor",
              test: /node_modules[\\/](react|react-dom|react-router|scheduler)/,
              includeDependenciesRecursively: false,
            },
            {
              name: "antd-vendor",
              test: /node_modules[\\/](@ant-design|antd|rc-|@rc-component)/,
              includeDependenciesRecursively: false,
              maxSize: 800_000,
            },
            {
              name: "markdown-vendor",
              test: /node_modules[\\/](mermaid|marked|shiki|katex)/,
              includeDependenciesRecursively: false,
            },
          ],
        },
      },
    },
  },
})

import { StrictMode } from "react"
import { createRoot } from "react-dom/client"
import { BrowserRouter } from "react-router-dom"
import { ConfigProvider, App as AntdApp } from "antd"
import App from "./App"
import "./index.css"

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ConfigProvider
      theme={{
        token: {
          colorPrimary: "#10a37f",
          colorInfo: "#10a37f",
          colorBgContainer: "#ffffff",
          colorBgLayout: "#f7f7f8",
          colorBorderSecondary: "#e5e5e5",
          colorText: "#0d0d0d",
          colorTextDescription: "#6b6b6b",
          borderRadius: 10,
          fontFamily: '"IBM Plex Sans", "Noto Sans SC", "Segoe UI", sans-serif',
        },
        components: {
          Button: { defaultHoverBorderColor: "#d1d1d1", defaultHoverColor: "#0d0d0d" },
          Drawer: { colorBgElevated: "#ffffff" },
        },
      }}
    >
      <AntdApp>
        <BrowserRouter>
          <App />
        </BrowserRouter>
      </AntdApp>
    </ConfigProvider>
  </StrictMode>,
)

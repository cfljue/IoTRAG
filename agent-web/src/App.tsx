import { lazy, Suspense } from "react"
import { Routes, Route, Navigate } from "react-router-dom"

const ChatPage = lazy(() => import("./pages/ChatPage"))
const LabPage = lazy(() => import("./pages/LabPage"))

export default function App() {
  return (
    <Suspense fallback={<div className="route-loading">正在加载…</div>}>
      <Routes>
        <Route path="/" element={<Navigate to="/chat" replace />} />
        <Route path="/chat" element={<ChatPage />} />
        <Route path="/chat/:sessionId" element={<ChatPage />} />
        <Route path="/lab" element={<Navigate to="/lab/overview" replace />} />
        <Route path="/lab/:section" element={<LabPage />} />
        <Route path="*" element={<Navigate to="/chat" replace />} />
      </Routes>
    </Suspense>
  )
}

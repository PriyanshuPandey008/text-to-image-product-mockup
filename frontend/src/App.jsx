import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import Navbar from './components/Navbar'
import Home from './pages/Home'
import Work from './pages/Work'
import Gallery from './pages/Gallery'
import ModelInfo from './pages/ModelInfo'

function App() {
  return (
    <BrowserRouter>
      <div className="app-shell">
        <Navbar />
        <main className="main-content">
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/work" element={<Work />} />
            <Route path="/gallery" element={<Gallery />} />
            <Route path="/models" element={<ModelInfo />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </main>
        <footer className="footer">
          <div className="container footer-inner">
            <span>
              Mockup AI Studio · SDXL Base 1.0 + Product LoRA (Rank 16) + Qwen 2.5
            </span>
            <span className="footer-note">
              AI concept generator for product ideation · CLIP similarity is an alignment metric, not a quality guarantee
            </span>
          </div>
        </footer>
      </div>
    </BrowserRouter>
  )
}

export default App

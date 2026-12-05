import { NavLink, Link } from 'react-router-dom'
import { Cpu, Images, Sparkles, Wand2 } from 'lucide-react'

function Navbar() {
  return (
    <header className="navbar">
      <div className="container navbar-inner">
        <Link to="/" className="brand">
          <span className="brand-badge">
            <Sparkles size={18} />
          </span>
          <span className="brand-text">
            <span>Mockup AI Studio</span>
            <span className="brand-sub">SDXL · Product LoRA</span>
          </span>
        </Link>

        <nav className="nav-links" aria-label="Main navigation">
          <NavLink
            to="/"
            end
            className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
          >
            Home
          </NavLink>
          <NavLink
            to="/work"
            className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
          >
            <Wand2 size={15} />
            <span>Studio</span>
          </NavLink>
          <NavLink
            to="/gallery"
            className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
          >
            <Images size={15} />
            <span>Gallery</span>
          </NavLink>
          <NavLink
            to="/models"
            className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
          >
            <Cpu size={15} />
            <span>Model Info</span>
          </NavLink>
        </nav>
      </div>
    </header>
  )
}

export default Navbar

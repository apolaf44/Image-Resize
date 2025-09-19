import { NavLink, Route, Routes } from 'react-router-dom'
import CropPage from './pages/CropPage'
import OutpaintPage from './pages/OutpaintPage'
import CopyPage from './pages/CopyPage'

export default function App(){
  return (
    <div className="max-w-6xl mx-auto p-4">
      <header className="flex items-center justify-between mb-4">
        <h1 className="text-xl font-bold">Media Monks • Tools</h1>
        <nav className="flex gap-2">
          <NavLink to="/crop" className={({isActive})=>`chip ${isActive?'chip-active':''}`}>Smart Crop</NavLink>
          <NavLink to="/outpaint" className={({isActive})=>`chip ${isActive?'chip-active':''}`}>Outpainting</NavLink>
          <NavLink to="/copy" className={({isActive})=>`chip ${isActive?'chip-active':''}`}>Copy & Overlay</NavLink>
        </nav>
      </header>
      <main className="grid lg:grid-cols-1 gap-4">
        <Routes>
          <Route path="/" element={<OutpaintPage/>}/>
          <Route path="/crop" element={<CropPage/>}/>
          <Route path="/outpaint" element={<OutpaintPage/>}/>
          <Route path="/copy" element={<CopyPage/>}/>
        </Routes>
      </main>
    </div>
  )
}
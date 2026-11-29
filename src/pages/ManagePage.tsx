import { NavLink, Outlet } from "react-router-dom";
import { useTrafficLens } from "../hooks/useTrafficLens";
import { PageHead } from "../components/ui/primitives";
export default function ManagePage() {
  const s = useTrafficLens();
  return (
    <>
      <PageHead
        title="Quản lý camera"
        eyebrow="Nguồn dữ liệu"
        subtitle="Chuẩn bị video nguồn và phát thành các luồng camera mô phỏng."
      />
      <nav className="tabs" aria-label="Quản lý nguồn camera">
        <NavLink
          to="/manage/videos"
          className={({ isActive }) => `tab ${isActive ? "active" : ""}`}
        >
          Kho video nguồn<span>{s.sources.length}</span>
        </NavLink>
        <NavLink
          to="/manage/cameras"
          className={({ isActive }) => `tab ${isActive ? "active" : ""}`}
        >
          Camera giả lập<span>{s.cameras.length}</span>
        </NavLink>
      </nav>
      <Outlet />
    </>
  );
}

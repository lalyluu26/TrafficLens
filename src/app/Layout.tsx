import { useEffect, useState } from "react";
import {
  Link,
  NavLink,
  Outlet,
  useLocation,
  useNavigate,
} from "react-router-dom";
import { useTrafficLens } from "../hooks/useTrafficLens";
import { Button, Icon, Tag } from "../components/ui/primitives";
import type { IconName } from "../components/ui/primitives";
const demo = import.meta.env.VITE_SERVICE_MODE === "mock";
const nav: [string, string, IconName][] = [
  ["/overview", "Tổng quan", "dashboard"],
  ["/search", "Tra cứu thông minh", "search"],
  ["/manage/videos", "Quản lý camera", "camera"],
  ["/trace", "Truy vết", "route"],
  ["/saved", "Kho cá nhân", "bookmark"],
  ["/monitor", "Giám sát hệ thống", "activity"],
];
export default function Layout() {
  const s = useTrafficLens(),
    location = useLocation(),
    navigate = useNavigate(),
    [mobile, setMobile] = useState(false);
  const main = location.pathname.split("/")[1] || "overview",
    title: Record<string, string> = {
      overview: "Tổng quan",
      search: "Tra cứu thông minh",
      result: "Chi tiết kết quả",
      manage: "Quản lý camera",
      camera: "Chi tiết camera",
      saved: "Kho cá nhân",
      monitor: "Giám sát hệ thống",
      guide: "Hướng dẫn giao diện",
      trace: "Truy vết",
    };
  useEffect(() => {
    setMobile(false);
    document.title = `${title[main] || "TrafficLens"} · TrafficLens`;
    window.scrollTo({ top: 0, behavior: "instant" });
  }, [location.pathname]);
  return (
    <div id="application" className="app-shell">
      {mobile && <div className="nav-scrim" onClick={() => setMobile(false)} />}
      <aside
        className={`sidebar ${mobile ? "open" : ""}`}
        aria-label="Điều hướng chính"
      >
        <Link className="brand" to="/overview">
          <span className="brand-mark">
            <Icon name="camera" />
          </span>
          <span className="brand-text">
            TrafficLens<small>VIDEO INTELLIGENCE</small>
          </span>
        </Link>
        <div className="nav-group">KHÔNG GIAN LÀM VIỆC</div>
        <nav>
          {nav
            .filter(([path]) => demo || path !== "/trace")
            .map(([path, label, icon]) => {
              const active = path.startsWith("/manage")
                ? main === "manage" || main === "camera"
                : main === path.slice(1) ||
                  (main === "result" && path === "/search");
              return (
                <NavLink
                  key={path}
                  to={path}
                  className={`nav-link ${active ? "active" : ""}`}
                  aria-current={active ? "page" : undefined}
                >
                  <Icon name={icon} />
                  <span>{label}</span>
                  {path === "/saved" && <small>{s.saved.length}</small>}
                </NavLink>
              );
            })}
        </nav>
        <div className="sidebar-bottom">
          <div className="sidebar-note">
            <Tag>ĐỒ ÁN SE363</Tag>
            <p>
              Video có sẵn.
              <br />
              Camera giả lập.
              <br />
              Tra cứu tập trung.
            </p>
          </div>
          <NavLink
            className={`nav-link ${main === "guide" ? "active" : ""}`}
            to="/guide"
          >
            <Icon name="help" />
            <span>Hướng dẫn giao diện</span>
          </NavLink>
          <div className="sidebar-footer">
            <span className="avatar">N</span>
            <div>
              <strong>Không gian đồ án</strong>
              <small>Phiên bản giao diện 2.0</small>
            </div>
          </div>
        </div>
      </aside>
      <section className="workspace">
        <header className="topbar">
          <div className="row">
            <Button
              variant="ghost icon-btn mobile-menu"
              aria-label="Mở menu"
              onClick={() => setMobile(!mobile)}
            >
              <Icon name="menu" />
            </Button>
            <div className="breadcrumb">
              Không gian làm việc <span>/</span>
              <strong>{title[main]}</strong>
            </div>
          </div>
          <div className="topbar-actions">
            <span className="top-meta">
              {demo ? "Dữ liệu mẫu" : "Tra cứu video · DFN5B"}
            </span>
            <Button
              variant="secondary small"
              aria-label="Hướng dẫn giao diện"
              onClick={() => navigate("/guide")}
            >
              <Icon name="help" />
              <span>Hướng dẫn</span>
            </Button>
          </div>
        </header>
        {demo && (
          <div className="demo-banner">
            <Icon name="info" />
            <span>
              <strong>Bản mẫu tương tác</strong> · Dữ liệu minh họa; chưa kết
              nối AI, Kafka hoặc Spark.
            </span>
          </div>
        )}
        <main id="main">
          <Outlet />
        </main>
        <footer className="app-footer">
          TrafficLens · Phạm vi đã thu gọn cho đồ án{" "}
          <span>Video nguồn → Camera giả lập → Tra cứu → Lưu kết quả</span>
        </footer>
      </section>
    </div>
  );
}

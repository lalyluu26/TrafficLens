import type { ButtonHTMLAttributes, PropsWithChildren, ReactNode } from "react";
import {
  Activity,
  ArrowDown,
  ArrowUp,
  Bookmark,
  Camera,
  Check,
  CheckCircle,
  ChevronLeft,
  ChevronRight,
  Clock,
  Copy,
  Database,
  Download,
  ExternalLink,
  Eye,
  FileVideo,
  Folder,
  Grid2X2,
  GripVertical,
  HelpCircle,
  Image,
  Info,
  LayoutDashboard,
  MapPin,
  Maximize,
  Menu,
  Pause,
  Play,
  Plus,
  RefreshCw,
  Route,
  Search,
  Server,
  Settings,
  SquarePen,
  Trash2,
  Upload,
  X,
  Zap,
} from "lucide-react";
const icons = {
  activity: Activity,
  "arrow-down": ArrowDown,
  "arrow-up": ArrowUp,
  bookmark: Bookmark,
  camera: Camera,
  check: Check,
  "check-circle": CheckCircle,
  "chevron-left": ChevronLeft,
  "chevron-right": ChevronRight,
  clock: Clock,
  copy: Copy,
  database: Database,
  download: Download,
  external: ExternalLink,
  eye: Eye,
  file: FileVideo,
  folder: Folder,
  grid: Grid2X2,
  grip: GripVertical,
  help: HelpCircle,
  image: Image,
  info: Info,
  dashboard: LayoutDashboard,
  location: MapPin,
  maximize: Maximize,
  menu: Menu,
  pause: Pause,
  play: Play,
  plus: Plus,
  refresh: RefreshCw,
  route: Route,
  search: Search,
  server: Server,
  settings: Settings,
  edit: SquarePen,
  trash: Trash2,
  upload: Upload,
  x: X,
  spark: Zap,
  video: FileVideo,
};
export type IconName = keyof typeof icons;
export function Icon({ name }: { name: IconName }) {
  const Component = icons[name];
  return <Component className="icon" strokeWidth={1.8} aria-hidden="true" />;
}
export function Button({
  variant = "secondary",
  className = "",
  children,
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: string }) {
  return (
    <button type="button" className={`btn ${variant} ${className}`} {...props}>
      {children}
    </button>
  );
}
export function Tag({
  tone = "gray",
  children,
}: PropsWithChildren<{ tone?: string }>) {
  return <span className={`tag ${tone}`}>{children}</span>;
}
export function PageHead({
  title,
  subtitle,
  eyebrow = "TRAFFICLENS",
  actions,
}: {
  title: string;
  subtitle?: string;
  eyebrow?: string;
  actions?: ReactNode;
}) {
  return (
    <div className="page-head">
      <div>
        <div className="eyebrow">{eyebrow}</div>
        <h1 className="page-title">{title}</h1>
        {subtitle && <p className="subtitle">{subtitle}</p>}
      </div>
      <div className="actions">{actions}</div>
    </div>
  );
}
export function Panel({
  title,
  actions,
  children,
  className = "",
}: PropsWithChildren<{
  title?: string;
  actions?: ReactNode;
  className?: string;
}>) {
  return (
    <section className={`panel ${className}`}>
      {title && (
        <header className="panel-head">
          <h2>{title}</h2>
          {actions}
        </header>
      )}
      <div className="panel-body">{children}</div>
    </section>
  );
}
export function Field({
  label,
  hint,
  children,
}: PropsWithChildren<{ label: string; hint?: string }>) {
  return (
    <label className="field">
      <span>{label}</span>
      {children}
      {hint && <small className="muted">{hint}</small>}
    </label>
  );
}
export function Progress({
  value,
  className = "",
}: {
  value: number;
  className?: string;
}) {
  return (
    <div className={`progress ${className}`}>
      <span style={{ width: `${Math.max(0, Math.min(100, value))}%` }} />
    </div>
  );
}
export function Empty({
  title,
  children,
}: PropsWithChildren<{ title: string }>) {
  return (
    <div className="empty">
      <h3>{title}</h3>
      {children}
    </div>
  );
}

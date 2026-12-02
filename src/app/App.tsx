import { useEffect } from "react";
import { HashRouter, Navigate, Route, Routes } from "react-router-dom";
import { service } from "../services";
import { FeedbackProvider } from "./Feedback";
import Layout from "./Layout";
import OverviewPage from "../pages/OverviewPage";
import SearchPage from "../pages/SearchPage";
import ResultPage from "../pages/ResultPage";
import SavedPage from "../pages/SavedPage";
import ManagePage from "../pages/ManagePage";
import SourcesPage from "../pages/SourcesPage";
import CamerasPage from "../pages/CamerasPage";
import CameraDetailPage from "../pages/CameraDetailPage";
import MonitorPage from "../pages/MonitorPage";
import GuidePage from "../pages/GuidePage";
import TracePage from "../pages/TracePage";
export default function App() {
  useEffect(() => service.start(), []);
  return (
    <HashRouter>
      <FeedbackProvider>
        <Routes>
          <Route element={<Layout />}>
            <Route index element={<Navigate to="/overview" replace />} />
            <Route path="overview" element={<OverviewPage />} />
            <Route path="search" element={<SearchPage />} />
            <Route path="result/:id" element={<ResultPage />} />
            <Route path="saved" element={<SavedPage />} />
            <Route path="manage" element={<ManagePage />}>
              <Route index element={<Navigate to="videos" replace />} />
              <Route path="videos" element={<SourcesPage />} />
              <Route path="cameras" element={<CamerasPage />} />
            </Route>
            <Route path="camera/:id" element={<CameraDetailPage />} />
            <Route path="monitor" element={<MonitorPage />} />
            <Route path="guide" element={<GuidePage />} />
            <Route path="trace" element={<TracePage />} />
            <Route path="*" element={<Navigate to="/overview" replace />} />
          </Route>
        </Routes>
      </FeedbackProvider>
    </HashRouter>
  );
}

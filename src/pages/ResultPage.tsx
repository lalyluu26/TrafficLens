import { useCallback, useEffect, useRef, useState } from "react";
import { useLocation, useNavigate, useParams } from "react-router-dom";
import { useTrafficLens } from "../hooks/useTrafficLens";
import { service } from "../services";
import { getResults } from "../services/selectors";
import { downloadFrame } from "../utils/downloadFrame";
import { date, time } from "../utils/format";
import { RiderDetails } from "../components/search/RiderDetails";
import { useFeedback } from "../app/Feedback";
import { useBookmarkActions } from "../components/search/BookmarkActions";
import { useVideoSeekKeys } from "../hooks/useVideoSeekKeys";
import { Button, Icon, PageHead, Tag } from "../components/ui/primitives";
import { Scene } from "../components/Scene";
import { ResultMedia } from "../components/search/ResultMedia";
import { EvidenceVideo } from "../components/search/EvidenceVideo";
import { EvidenceFrame } from "../components/search/EvidenceFrame";
import { ColorEvidence } from "../components/search/ColorEvidence";
import {
  activityLabels,
  colorLabels,
  directionLabels,
  motionLabels,
  vehicleLabels,
} from "../data/labels";

const colorReasons: Record<string, string> = {
  too_small: "ảnh đối tượng quá nhỏ",
  occluded: "phần thân xe bị che khuất",
  conflicting_views: "màu chưa nhất quán giữa các khung hình",
  low_confidence: "chưa đủ bằng chứng để xác định màu",
  weak_paint_support: "vùng sơn còn lại quá ít để xác nhận màu đỏ",
};
export default function ResultPage() {
  const { id } = useParams(),
    s = useTrafficLens(),
    r = getResults(s).find((r) => r.id === id),
    navigate = useNavigate(),
    location = useLocation(),
    ui = useFeedback(),
    bookmarks = useBookmarkActions();
  // Show the thumbnail moment while the verified start is being reconstructed.
  const initialPosition = (r?.boxesUrl ? r.offset : r?.firstOffset) ?? r?.offset ?? 0;
  const autoStart = useRef(true);
  const [position, setPosition] = useState(initialPosition),
    [seekRequest, setSeekRequest] = useState(0),
    [showBoxes, setShowBoxes] = useState(true),
    [playing, setPlaying] = useState(false);
  const [trackRange, setTrackRange] = useState<{
    id: string;
    first: number;
    last: number;
  } | null>(null);
  const onTrackRange = useCallback(
    (first: number, last: number) => {
      if (!id) return;
      setTrackRange({ id, first, last });
      if (autoStart.current) {
        autoStart.current = false;
        setPosition(first);
        setSeekRequest((request) => request + 1);
      }
    },
    [id],
  );
  const firstOffset =
      trackRange?.id === id ? trackRange?.first : r?.firstOffset,
    lastOffset = trackRange?.id === id ? trackRange?.last : r?.lastOffset;
  const src = s.sources.find((v) => v.id === r?.sourceId),
    cam = s.cameras.find((c) => c.id === r?.cameraId),
    m = s.saved.find((m) => m.id === id),
    start = Math.max(
      0,
      Math.min((r?.offset || 0) - 10, firstOffset ?? Infinity),
    ),
    end = Math.min(
      src?.duration || 0,
      r?.availableUntil || 0,
      Math.max((r?.offset || 0) + 10, lastOffset ?? 0),
    );
  const seekTo = (seconds: number) => {
    autoStart.current = false;
    setPosition(seconds);
    setSeekRequest((request) => request + 1);
  };
  useVideoSeekKeys((delta) => {
    seekTo(Math.max(start, Math.min(end, position + delta)));
  });
  useEffect(() => {
    autoStart.current = true;
    setPosition(initialPosition);
    setSeekRequest((request) => request + 1);
    setPlaying(false);
  }, [id, initialPosition]);
  // Backend results come with real evidence: the original video drives the position.
  const live = !!(r?.trackId && src?.objectUrl),
    stop = useCallback(() => setPlaying(false), []);
  const togglePlayback = () => {
    if (!playing) {
      if (
        live &&
        showBoxes &&
        trackRange?.id === id &&
        firstOffset !== undefined &&
        lastOffset !== undefined &&
        position >= lastOffset
      )
        seekTo(Math.max(start, firstOffset));
      else if (position >= end) seekTo(start);
    }
    setPlaying(!playing);
  };
  useEffect(() => {
    if (!playing || live) return;
    const timer = setInterval(
      () =>
        setPosition((p) => {
          if (p + 1 >= end) {
            setPlaying(false);
            return end;
          }
          return p + 1;
        }),
      1000,
    );
    return () => clearInterval(timer);
  }, [playing, end, live]);
  if (!r || !src || !cam)
    return (
      <PageHead
        title="Không tìm thấy kết quả"
        subtitle="Kết quả không còn trong dữ liệu mẫu hiện tại."
        actions={
          <Button onClick={() => navigate("/search")}>Về tra cứu</Button>
        }
      />
    );
  const returnTo =
    (location.state as { returnTo?: string } | null)?.returnTo || "/search";
  const frames = [-10, -5, 0, 5, 10]
    .map((delta) => ({ offset: r.offset + delta, delta }))
    .filter((f) => f.offset >= start && f.offset <= end);
  return (
    <>
      <div className="back-row">
        <Button variant="ghost" onClick={() => navigate(returnTo)}>
          <Icon name="chevron-left" />
          {returnTo === "/saved" ? "Quay lại kho cá nhân" : "Quay lại kết quả"}
        </Button>
      </div>
      <PageHead
        title="Chi tiết cảnh đã tìm thấy"
        subtitle={`${cam.id} · ${cam.name} · ${date(r.time, true)} · ${live ? "Thời gian ghi hình" : "Thời gian mô phỏng"}`}
        eyebrow="KẾT QUẢ TRA CỨU"
        actions={
          <Button variant="primary" onClick={() => bookmarks.toggle(r.id)}>
            <Icon name={m ? "check" : "bookmark"} />
            {m ? "Đã lưu" : "Lưu kết quả"}
          </Button>
        }
      />
      <div className="detail-layout">
        <div>
          <section className="panel result-player">
            <div className="result-stage">
              {live && src.objectUrl ? (
                <EvidenceVideo
                  key={r.id}
                  url={src.objectUrl}
                  boxesUrl={r.boxesUrl}
                  showBoxes={showBoxes}
                  onTrackRange={onTrackRange}
                  position={position}
                  seekRequest={seekRequest}
                  playing={playing}
                  end={end}
                  onPosition={setPosition}
                  onStop={stop}
                />
              ) : (
                <Scene scene={src.scene} time={position} />
              )}
              <div className="player-corner">
                <Icon name="camera" />
                {cam.id}
                <span>·</span>
                {time(position)} trong file
              </div>
              {!playing && (
                <div className="player-center">
                  <Button
                    variant="player-play"
                    aria-label="Phát đoạn minh họa"
                    onClick={togglePlayback}
                  >
                    <Icon name="play" />
                  </Button>
                </div>
              )}
            </div>
            <div className="player-controls">
              <div className="row space-between">
                <p className="small muted">Phím ← / →: lùi hoặc tua 5 giây.</p>
                {live && (
                  <label className="check-row small">
                    <input
                      type="checkbox"
                      checked={showBoxes}
                      onChange={(event) => {
                        autoStart.current = false;
                        setShowBoxes(event.target.checked);
                      }}
                    />
                    Khoanh đối tượng
                  </label>
                )}
              </div>
              <div className="row space-between">
                <div className="actions">
                  <Button
                    variant="ghost small"
                    onClick={() => seekTo(Math.max(start, position - 5))}
                  >
                    <Icon name="chevron-left" />
                    Lùi 5 giây
                  </Button>
                  <Button variant="secondary small" onClick={togglePlayback}>
                    <Icon name={playing ? "pause" : "play"} />
                    {playing ? "Tạm dừng" : "Phát"}
                  </Button>
                  <Button
                    variant="ghost small"
                    onClick={() => seekTo(Math.min(end, position + 5))}
                  >
                    Tiến 5 giây
                    <Icon name="chevron-right" />
                  </Button>
                </div>
                <span className="small mono">
                  {time(position)} / {time(end)}
                </span>
              </div>
              <input
                aria-label="Vị trí xem video"
                type="range"
                min={start}
                max={end}
                step={0.1}
                value={position}
                onChange={(e) => seekTo(Number(e.target.value))}
              />
              <div className="row space-between small muted">
                <span>Đoạn từ {time(start)}</span>
                <span>Đến {time(end)}</span>
              </div>
              {live &&
                firstOffset !== undefined &&
                lastOffset !== undefined && (
                  <p className="small muted">
                    Theo dõi đối tượng từ {time(firstOffset)} đến{" "}
                    {time(lastOffset)}.
                  </p>
                )}
            </div>
          </section>
          <section className="panel section-gap">
            <header className="panel-head">
              <h2>Các khung hình lân cận</h2>
              <span className="small muted">Chọn để xem tại thời điểm đó</span>
            </header>
            <div className="panel-body filmstrip">
              {frames.map((f) => (
                <button
                  key={f.offset}
                  className={`filmstrip-item ${Math.abs(position - f.offset) < 0.5 ? "selected" : ""}`}
                  onClick={() => {
                    seekTo(f.offset);
                  }}
                >
                  {live && src.objectUrl ? (
                    <EvidenceFrame
                      key={`${src.objectUrl}:${f.offset}`}
                      url={src.objectUrl}
                      offset={f.offset}
                    />
                  ) : (
                    <Scene scene={src.scene} time={f.offset} label="" />
                  )}
                  <span>
                    {f.delta === 0
                      ? "Kết quả tìm được"
                      : `${f.delta > 0 ? "+" : ""}${f.delta} giây`}
                  </span>
                  <small>{time(f.offset)}</small>
                </button>
              ))}
            </div>
          </section>
          <p className="section-note">
            {live
              ? "Đoạn video gốc quanh thời điểm phát hiện. Thanh tua này chỉ đổi phần đang xem; không điều khiển camera hoặc pipeline."
              : "Các cảnh mẫu là hình minh họa có chuyển động mô phỏng. Thanh tua này chỉ đổi phần đang xem; không điều khiển camera hoặc pipeline."}
          </p>
          {live && r.boxesUrl && (r.vehicleType === "car" || r.vehicleType === "motorcycle") && (
            <ColorEvidence key={r.id} result={r} seek={(seconds) => { stop(); seekTo(seconds); }} />
          )}
        </div>
        <aside className="panel result-info">
          <div className="panel-body">
            <Tag tone="blue">{live ? "KẾT QUẢ AI" : "KẾT QUẢ MẪU"}</Tag>
            {live && r.thumbnailUrl && (
              <div className="section-gap">
                <ResultMedia result={r} label="Ảnh minh chứng" />
              </div>
            )}
            <h2>{r.title}</h2>
            <dl className="meta-list">
              {[
                ["Camera", `${cam.id} · ${cam.name}`],
                ["Video nguồn", src.name],
                ["Thời điểm trong file", time(r.offset)],
                ["Ngày mô phỏng", date(r.time, true)],
                [
                  live ? "Điểm xếp hạng" : "Điểm tương đồng mẫu",
                  `${r.score.toFixed(2)} · Không phải xác suất`,
                ],
                ["Dữ liệu đã xử lý tới", time(r.indexedUntil)],
                ...(r.vehicleType
                  ? [
                      [
                        "Loại đối tượng",
                        `${vehicleLabels[r.vehicleType] || r.vehicleType}${r.confidence !== undefined ? ` · tin cậy ${r.confidence.toFixed(2)}` : ""}`,
                      ],
                    ]
                  : []),
                ...(r.vehicleType
                  ? [
                      [
                        "Màu",
                        r.color
                          ? colorLabels[r.color] || r.color
                          : `Không rõ · ${colorReasons[r.colorEvidence?.reason || ""] || "chưa đủ bằng chứng để xác định màu"}`,
                      ],
                    ]
                  : []),
                ...(live ? [["Hướng", r.motion === "stopped" ? "Đứng yên" : directionLabels[r.direction ?? ""] ?? "Không xác định"]] : []),
                ...(r.motion
                  ? [
                      [
                        "Chuyển động",
                        `${motionLabels[r.motion] || r.motion}${r.stopSeconds ? ` · đứng yên ${Math.round(r.stopSeconds)} giây` : ""}`,
                      ],
                    ]
                  : []),
                ...(r.activity
                  ? [["Hành vi", activityLabels[r.activity] || r.activity]]
                  : []),
                ...(r.plate ? [["Biển số (OCR)", r.plate]] : []),
                ...(r.firstOffset !== undefined && r.lastOffset !== undefined
                  ? [
                      [
                        "Xuất hiện trong file",
                        `${time(r.firstOffset)} → ${time(r.lastOffset)}`,
                      ],
                    ]
                  : []),
              ].map(([label, value]) => (
                <div key={label}>
                  <dt>{label}</dt>
                  <dd>{value}</dd>
                </div>
              ))}
            </dl>
            {r.trackId && <RiderDetails result={r} />}
            <div className="divider" />
            <div className="stack">
              <Button
                variant="primary"
                onClick={() =>
                  void ui.attempt(
                    async () => {
                      await service.command({
                        type: "search.update",
                        patch: {
                          mode: "image",
                          referenceId: r.id,
                          imageTarget: null,
                          imageName: `Khung hình ${r.cameraId} tại ${time(r.offset)}`,
                          executed: false,
                          camera: "all",
                        },
                      });
                      navigate("/search");
                    },
                    "Đã dùng khung hình làm ảnh tham chiếu. Bấm Tìm kiếm.",
                    false,
                  )
                }
              >
                <Icon name="image" />
                Tìm cảnh tương tự
              </Button>
              {r.trackId && (
                <Button
                  variant="primary"
                  onClick={() =>
                    void ui.attempt(
                      async () => {
                        await service.command({
                          type: "trace.start",
                          resultId: r.id,
                        });
                        navigate("/trace");
                      },
                      undefined,
                      false,
                    )
                  }
                >
                  <Icon name="route" />
                  Truy vết phương tiện này
                </Button>
              )}
              <Button
                onClick={() =>
                  void ui.attempt(() => downloadFrame(r), undefined, false)
                }
              >
                <Icon name="download" />
                {r.thumbnailUrl ? "Tải ảnh minh chứng" : "Tải ảnh minh họa"}
              </Button>
              {m && (
                <Button onClick={() => bookmarks.collections(r.id)}>
                  <Icon name="folder" />
                  Thêm vào bộ sưu tập
                </Button>
              )}
              <Button
                variant="ghost"
                onClick={() => navigate(`/camera/${cam.id}`)}
              >
                <Icon name="camera" />
                Mở camera nguồn
              </Button>
            </div>
            <p className="small muted section-gap">
              Tìm cảnh tương tự hỗ trợ tra cứu nhiều nguồn; không xác nhận cùng
              một phương tiện.
            </p>
          </div>
        </aside>
      </div>
    </>
  );
}

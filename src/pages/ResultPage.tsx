import { useCallback, useEffect, useState } from "react";
import { useLocation, useNavigate, useParams } from "react-router-dom";
import { useTrafficLens } from "../hooks/useTrafficLens";
import { service } from "../services";
import { getResults } from "../services/selectors";
import { downloadFrame } from "../utils/downloadFrame";
import { date, time } from "../utils/format";
import { useFeedback } from "../app/Feedback";
import { useBookmarkActions } from "../components/search/BookmarkActions";
import { useVideoSeekKeys } from "../hooks/useVideoSeekKeys";
import { Button, Icon, PageHead, Tag } from "../components/ui/primitives";
import { Scene } from "../components/Scene";
import { ResultMedia } from "../components/search/ResultMedia";
import { EvidenceVideo } from "../components/search/EvidenceVideo";
import { EvidenceFrame } from "../components/search/EvidenceFrame";
import {
  activityLabels,
  colorLabels,
  motionLabels,
  vehicleLabels,
} from "../data/labels";
export default function ResultPage() {
  const { id } = useParams(),
    s = useTrafficLens(),
    r = getResults(s).find((r) => r.id === id),
    navigate = useNavigate(),
    location = useLocation(),
    ui = useFeedback(),
    bookmarks = useBookmarkActions();
  const [position, setPosition] = useState(r?.offset || 0),
    [seekRequest, setSeekRequest] = useState(0),
    [playing, setPlaying] = useState(false);
  const src = s.sources.find((v) => v.id === r?.sourceId),
    cam = s.cameras.find((c) => c.id === r?.cameraId),
    m = s.saved.find((m) => m.id === id),
    start = Math.max(
      0,
      Math.min(r?.offset ?? 0, r?.alignmentStart ?? Infinity) - 10,
    ),
    end = Math.min(
      src?.duration || 0,
      r?.availableUntil || 0,
      Math.max(r?.offset ?? 0, r?.nextOffset ?? 0) + 10,
    );
  useVideoSeekKeys((delta) => {
    setPosition((current) => Math.max(start, Math.min(end, current + delta)));
  });
  useEffect(() => {
    setPosition(r?.offset || 0);
    setPlaying(false);
  }, [id, r?.offset]);
  // Backend results come with real evidence: the original video drives the position.
  const live = !!(r?.thumbnailUrl && src?.objectUrl),
    stop = useCallback(() => setPlaying(false), []);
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
        subtitle="Kết quả không còn trong chỉ mục hiện tại."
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
                  url={src.objectUrl}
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
                    aria-label={
                      live ? "Phát video nguồn" : "Phát đoạn minh họa"
                    }
                    onClick={() => {
                      if (position >= end) setPosition(start);
                      setPlaying(true);
                    }}
                  >
                    <Icon name="play" />
                  </Button>
                </div>
              )}
            </div>
            <div className="player-controls">
              <p className="small muted">Phím ← / →: lùi hoặc tua 5 giây.</p>
              <div className="row space-between">
                <div className="actions">
                  <Button
                    variant="ghost small"
                    onClick={() => setPosition(Math.max(start, position - 5))}
                  >
                    <Icon name="chevron-left" />
                    Lùi 5 giây
                  </Button>
                  <Button
                    variant="secondary small"
                    onClick={() => {
                      if (position >= end) setPosition(start);
                      setPlaying(!playing);
                    }}
                  >
                    <Icon name={playing ? "pause" : "play"} />
                    {playing ? "Tạm dừng" : "Phát"}
                  </Button>
                  <Button
                    variant="ghost small"
                    onClick={() => setPosition(Math.min(end, position + 5))}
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
                step={1}
                value={position}
                onChange={(e) => setPosition(Number(e.target.value))}
              />
              <div className="row space-between small muted">
                <span>Đoạn từ {time(start)}</span>
                <span>Đến {time(end)}</span>
              </div>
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
                  className={`filmstrip-item ${position === f.offset ? "selected" : ""}`}
                  onClick={() => {
                    setPosition(f.offset);
                    setSeekRequest((request) => request + 1);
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
            {(
              [
                ["Cảnh thứ hai", r.nextOffset],
                ["Đầu clip", r.alignmentStart],
              ] as const
            ).map(
              ([label, at]) =>
                at !== undefined && (
                  <Button
                    key={label}
                    onClick={() => {
                      setPosition(at);
                      setSeekRequest((v) => v + 1);
                    }}
                  >
                    {label} · {at.toFixed(2)} s
                  </Button>
                ),
            )}
            <dl className="meta-list">
              {[
                ["Camera", `${cam.id} · ${cam.name}`],
                ["Video nguồn", src.name],
                ["Thời điểm trong file", time(r.offset)],
                [
                  live ? "Thời điểm ghi hình" : "Ngày mô phỏng",
                  date(r.time, true),
                ],
                [
                  live ? "Điểm xếp hạng" : "Điểm tương đồng mẫu",
                  r.pixelMse !== undefined
                    ? "MSE " + r.pixelMse.toFixed(2)
                    : (r.videoScore ?? r.score).toFixed(4),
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
                ...(r.color ? [["Màu", colorLabels[r.color] || r.color]] : []),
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
                          options: {},
                          referenceId: r.id,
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
              Tìm cảnh tương tự trên các khung hình đã lập chỉ mục.
            </p>
          </div>
        </aside>
      </div>
    </>
  );
}

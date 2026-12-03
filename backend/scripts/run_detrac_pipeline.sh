#!/usr/bin/env bash
# UA-DETRAC → TrafficLens end to end (steps 1-6), in one command. Idempotent: every step keeps what is
# already done and valid, so the script can be re-run at any time. No file of the original code base is edited.
#
#   backend/scripts/run_detrac_pipeline.sh            # every step
#   backend/scripts/run_detrac_pipeline.sh 1 2 3 4    # data only (no Docker)
#   backend/scripts/run_detrac_pipeline.sh 5 6        # PostGIS + migration, stack + ingest + API check
#
#   1 images + XML of MVI_20011, MVI_20012, MVI_20032 from the downloaded zips → backend/data/raw/detrac/
#   2 image sequences → MP4 H.264 (scripts/detrac_to_mp4.py)           → backend/data/processed/videos/
#   3 provenance manifest (scripts/build_manifest.py) + metadata        → backend/data/manifest.detrac.{csv,jsonl}
#   4 OpenStreetMap roads (scripts/osm_lookup.py)                       → backend/data/osm/, config/dataset.detrac.yaml
#   5 PostGIS container + alembic upgrade head (table events)          → \d events
#   6 docker compose -f docker-compose.yml -f docker-compose.detrac.yml up, ingest, GET /api/events
#
# Settings: environment, or backend/.env.detrac (git-ignored; template scripts/detrac/detrac.env.example).
# Requirements: Python ≥ 3.11, ffmpeg/ffprobe, Docker with Compose v2, curl. Works in Git Bash on Windows.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_DIR="$(cd "$BACKEND_DIR/.." && pwd)"
if [ -f "$BACKEND_DIR/.env.detrac" ]; then set -a; . "$BACKEND_DIR/.env.detrac"; set +a; fi

API_URL="${DETRAC_API_URL:-http://localhost:8000/api}"
BBOX="${DETRAC_BBOX:-116.30,39.85,116.50,39.95}"
TIME_RANGE="${DETRAC_TIME_RANGE:-2026-11-30T00:00:00Z/2026-11-30T23:59:59Z}"
STEPS=("$@")
[ ${#STEPS[@]} -eq 0 ] && STEPS=(1 2 3 4 5 6)

want() { local s; for s in "${STEPS[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1; }
banner() { printf '\n\033[1m=== Bước %s — %s\033[0m\n' "$1" "$2"; }
die() { printf '\033[31m[DỪNG] %s\033[0m\n' "$*" >&2; exit 1; }
native() { if command -v cygpath >/dev/null 2>&1; then cygpath -m "$1"; else printf '%s' "$1"; fi; }
# Compose from the repository root with relative file names: no Git Bash path conversion of -f arguments.
compose() { (cd "$REPO_DIR" && docker compose -f docker-compose.yml -f docker-compose.detrac.yml "$@"); }

venv_python() {
  if [ -x "$BACKEND_DIR/.venv/Scripts/python.exe" ]; then echo "$BACKEND_DIR/.venv/Scripts/python.exe"
  elif [ -x "$BACKEND_DIR/.venv/bin/python" ]; then echo "$BACKEND_DIR/.venv/bin/python"; fi
}

ensure_python() {
  PY="$(venv_python)"
  if [ -z "$PY" ]; then
    local base="${PYTHON:-}"
    if [ -z "$base" ]; then
      if command -v py >/dev/null 2>&1 && py -3.11 --version >/dev/null 2>&1; then base="py -3.11"
      elif command -v python3.11 >/dev/null 2>&1; then base="python3.11"
      else base="python3"; fi
    fi
    echo "[..] tạo backend/.venv bằng: $base"
    $base -m venv "$BACKEND_DIR/.venv"
    PY="$(venv_python)"
    [ -n "$PY" ] || die "Không tạo được backend/.venv"
  fi
  local req="$SCRIPT_DIR/detrac/requirements-detrac.txt" stamp="$BACKEND_DIR/.venv/.detrac-requirements.txt"
  if ! cmp -s "$req" "$stamp"; then  # install only when the requirements changed
    "$PY" -m pip install -q --disable-pip-version-check -r "$req"
    cp "$req" "$stamp"
  fi
}

# -B: no __pycache__ in the source tree; -X utf8: Chinese road names on any console; -I: isolated mode.
pyrun() { "$PY" -B -X utf8 -I "$@"; }

need_docker() {
  command -v docker >/dev/null 2>&1 || die "Không tìm thấy docker."
  docker info >/dev/null 2>&1 || die "Docker chưa chạy (mở Docker Desktop rồi chạy lại)."
  local base_running
  base_running="$(cd "$REPO_DIR" && docker compose -f docker-compose.yml ps -q --status running 2>/dev/null || true)"
  [ -z "$base_running" ] || die "Stack gốc 'trafficlens' đang chạy và giữ cùng cổng (5432, 6333, 9092, 8000). " \
    "Dừng nó trước: docker compose -f docker-compose.yml stop"
}

cd "$BACKEND_DIR"
ensure_python
echo "[ok] Python: $("$PY" -c 'import sys; print(sys.version.split()[0])') ($PY)"

if want 1; then
  banner 1 "Ảnh + nhãn XML của 3 sequence (chỉ đọc đúng phần cần trong file zip)"
  args=()
  [ -n "${DETRAC_ZIP_DIR:-}" ] && args=(--zip-dir "$(native "$DETRAC_ZIP_DIR")")
  pyrun scripts/detrac/fetch_detrac.py ${args[@]+"${args[@]}"}  # empty-array safe with set -u (bash 3.2)
fi

if want 2; then
  banner 2 "Chuỗi ảnh → MP4 H.264 (scripts/detrac_to_mp4.py gốc) + kiểm tra ffprobe"
  pyrun scripts/detrac/detrac_to_mp4.py
fi

if want 3; then
  banner 3 "Manifest nguồn gốc (scripts/build_manifest.py gốc) + metadata"
  pyrun scripts/detrac/detrac_manifest_adapter.py
fi

if want 4; then
  banner 4 "OpenStreetMap quanh camera (scripts/osm_lookup.py gốc) + config/dataset.detrac.yaml"
  pyrun scripts/detrac/run_detrac_osm.py
fi

if want 5; then
  banner 5 "PostGIS + alembic upgrade head (bảng events)"
  need_docker
  compose up -d --wait --wait-timeout 300 postgres
  "$PY" -B -X utf8 -I -m alembic -c scripts/detrac/alembic.ini upgrade head
  compose exec -T postgres psql -U trafficlens -d trafficlens -c '\d events'
  shape="$(compose exec -T postgres psql -U trafficlens -d trafficlens -tAc \
    "SELECT (SELECT count(*) FROM information_schema.columns WHERE table_name = 'events') || '|' ||
            (SELECT string_agg(indexname, ',' ORDER BY indexname) FROM pg_indexes
              WHERE tablename = 'events' AND indexname <> 'events_pkey')" | tr -d '\r')"
  expected="12|ix_events_geom,ix_events_status_start_time,ix_events_type_start_time"
  [ "$shape" = "$expected" ] || die "Bảng events sai cấu trúc: '$shape' (cần '$expected')"
  echo "[DoD PASS] events: 12 cột, 3 index (GiST geom; B-tree type+start_time; B-tree status+start_time)"
fi

if want 6; then
  banner 6 "docker compose (base + detrac) up → ingest → GET /api/events"
  need_docker
  compose up -d --build --wait --wait-timeout 600
  # MSYS_NO_PATHCONV: Git Bash must not rewrite the container path /opt/detrac/... into C:/Program Files/Git/...
  MSYS_NO_PATHCONV=1 compose exec -T api python -I /opt/detrac/ingest_detrac_events.py
  tmp="$(mktemp)"
  trap 'rm -f "$tmp"' EXIT
  url="$API_URL/events?bbox=$BBOX&time_range=$TIME_RANGE"
  echo "\$ curl \"$url\""
  code="$(curl -s -o "$tmp" -w '%{http_code}' "$url")"
  [ "$code" = "200" ] || die "GET /api/events trả về HTTP $code: $(head -c 300 "$tmp")"
  pyrun - "$(native "$tmp")" <<'PY'
import collections, json, sys
fc = json.load(open(sys.argv[1], encoding="utf-8"))
assert fc.get("type") == "FeatureCollection", "không phải GeoJSON FeatureCollection"
by_source = collections.Counter(f["properties"]["source"] for f in fc["features"])
for source, n in sorted(by_source.items()):
    print(f"    {source:<22} {n} feature")
ok = len(by_source) >= 3
print(f"[DoD {'PASS' if ok else 'FAIL'}] HTTP 200 GeoJSON: {fc['numberReturned']} feature từ {len(by_source)} sequence")
sys.exit(0 if ok else 1)
PY
  errors="$(compose logs --no-color api postgres kafka qdrant 2>&1 | grep -ciE '\b(error|exception|traceback|fatal|critical)\b' || true)"
  [ "$errors" = "0" ] || { compose logs --no-color api postgres kafka qdrant 2>&1 \
    | grep -iE '\b(error|exception|traceback|fatal|critical)\b' | tail -20; die "Log container có $errors dòng lỗi"; }
  echo "[DoD PASS] log api/postgres/kafka/qdrant: không có dòng error/exception/traceback"
fi

printf '\n\033[32m[XONG] Các bước %s đã đạt.\033[0m\n' "${STEPS[*]}"
want 6 && echo "API: curl \"$API_URL/events?bbox=$BBOX&time_range=$TIME_RANGE\""
exit 0

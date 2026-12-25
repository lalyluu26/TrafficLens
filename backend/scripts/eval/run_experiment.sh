#!/usr/bin/env bash
# One Việc 2 experiment, end to end, on the evaluation stack (project trafficlens-eval), Git Bash, repository root:
#
#   bash backend/scripts/eval/run_experiment.sh <label> [TL_KEY=value ...]
#
#   bash backend/scripts/eval/run_experiment.sh e1-fps2      TL_SAMPLE_FPS=2
#   bash backend/scripts/eval/run_experiment.sh e2-conf025   TL_DETECTOR_CONFIDENCE=0.25
#   bash backend/scripts/eval/run_experiment.sh e3-yolov8s   TL_DETECTOR_WEIGHTS=/models/yolov8s.pt
#   bash backend/scripts/eval/run_experiment.sh e4-imgsz960  TL_EVAL_DETECTOR_IMGSZ=960      (reid_overlay)
#   bash backend/scripts/eval/run_experiment.sh e5-minframes1 TL_TRACK_MIN_FRAMES=1
#   bash backend/scripts/eval/run_experiment.sh e6-highconf035 TL_EVAL_TRACK_HIGH_CONF=0.35  (reid_overlay)
#
# E1 (another sampling rate) needs DETRAC cameras created at that fps, i.e. a fresh project of its own:
#   TL_EVAL_PROJECT=trafficlens-eval-fps2 TL_EVAL_FRESH=1 bash backend/scripts/eval/run_experiment.sh e1-fps2 TL_SAMPLE_FPS=2
# TL_EVAL_FRESH=1 = first run on a new project: model cache copied (read-only) from trafficlens-eval, README DETRAC
# steps 5-6 (alembic upgrade head, ingest_detrac_events.py), then "Xử lý" instead of "Xử lý lại".
# Việc 3 (ViCLIP-OT, docker-compose.viclip.yml), one project; the first run fresh, the next ones "Xử lý lại":
#   TL_EVAL_PROJECT=trafficlens-viclip TL_EVAL_FRESH=1 bash backend/scripts/eval/run_experiment.sh v1-viclip-replace \
#       TL_SAMPLE_FPS=2 TL_DETECTOR_CONFIDENCE=0.15 TL_VICLIP_MODE=replace
#   TL_EVAL_PROJECT=trafficlens-viclip bash backend/scripts/eval/run_experiment.sh v2-viclip-rerank \
#       TL_SAMPLE_FPS=2 TL_DETECTOR_CONFIDENCE=0.15 TL_VICLIP_MODE=rerank
# AI fixes (docker-compose.aifix.yml), alone or with TL_VICLIP_MODE: ... run_experiment.sh f1-aifix ... TL_AIFIX=1
# Every unset key keeps the baseline value (1 fps, conf 0.35, /models/yolov8n.pt, min frames 2, no overlay).
# Steps = README "Quy trình một thí nghiệm" + the Re-ID / class × stage diagnosis, in the order of the streaming
# Re-ID pipeline: ingestion (dump_frames) → processing ("Xử lý lại" both Offline runs) → detection / tracking
# (export_tracks_mot, eval_detection, eval_tracking) → Re-ID features (eval_reid) → class × stage (diagnose_classes)
# → index / query (eval_search) → performance (summarize, check_perf_logs, resources) → summary.md.
# Each command is appended to backend/data/eval/<id>/commands.log with the commit. Data is not deleted: "Xử lý lại"
# replaces the index of the previous experiment's runs (its result files in backend/data/eval/<old id>/ stay).
set -euo pipefail

[ $# -ge 1 ] || { sed -n '2,15p' "$0"; exit 2; }
label=$1; shift
TL_SAMPLE_FPS=1 TL_DETECTOR_CONFIDENCE=0.35 TL_DETECTOR_WEIGHTS=/models/yolov8n.pt TL_TRACK_MIN_FRAMES=2
TL_EVAL_DETECTOR_IMGSZ='' TL_EVAL_TRACK_HIGH_CONF=''
TL_VICLIP_MODE='' TL_VICLIP_COLOR=clip TL_SEMANTIC_MIN_SCORE=0.18 TL_VICLIP_RERANK_TOP_N=50 TL_AIFIX=0
TL_AIFIX_DETECTOR_IMGSZ=0  # 0 = 640 like the other experiments (docker-compose.aifix.yml defaults to 960)
TL_AIFIX_SEMANTIC_FULL_QUESTION=true  # false = f1 / f2: CLIP gets only the words the parser left over
TL_AIFIX_OTHER_VEHICLE=true TL_AIFIX_OTHER_MIN_CONF=0  # lỗi 3 (truck → "other"); false = f1–f3
for kv in "$@"; do
  case "${kv%%=*}" in
    TL_SAMPLE_FPS|TL_DETECTOR_CONFIDENCE|TL_DETECTOR_WEIGHTS|TL_TRACK_MIN_FRAMES|TL_EVAL_DETECTOR_IMGSZ|TL_EVAL_TRACK_HIGH_CONF\
    |TL_VICLIP_MODE|TL_VICLIP_COLOR|TL_SEMANTIC_MIN_SCORE|TL_VICLIP_RERANK_TOP_N|TL_AIFIX|TL_AIFIX_DETECTOR_IMGSZ\
    |TL_AIFIX_SEMANTIC_FULL_QUESTION|TL_AIFIX_OTHER_VEHICLE|TL_AIFIX_OTHER_MIN_CONF)
      printf -v "${kv%%=*}" '%s' "${kv#*=}" ;;
    *) echo "không hỗ trợ: $kv" >&2; exit 2 ;;
  esac
done
export TL_SAMPLE_FPS TL_DETECTOR_CONFIDENCE TL_DETECTOR_WEIGHTS TL_TRACK_MIN_FRAMES TL_EVAL_DETECTOR_IMGSZ TL_EVAL_TRACK_HIGH_CONF
# Việc 3 (backend/scripts/viclip): TL_VICLIP_MODE=replace → 768-D collection tracks_viclip; rerank → CLIP index "tracks"
# + side collection. TL_SEMANTIC_MIN_SCORE is passed to the API (default = core/config.py).
case "$TL_VICLIP_MODE" in
  '') TL_VECTOR_DIM=512 TL_QDRANT_COLLECTION=tracks ;;
  replace) TL_VECTOR_DIM=768 TL_QDRANT_COLLECTION=tracks_viclip ;;
  rerank) TL_VECTOR_DIM=512 TL_QDRANT_COLLECTION=tracks ;;
  *) echo "TL_VICLIP_MODE=replace|rerank" >&2; exit 2 ;;
esac
export TL_VICLIP_MODE TL_VICLIP_COLOR TL_SEMANTIC_MIN_SCORE TL_VICLIP_RERANK_TOP_N TL_VECTOR_DIM TL_QDRANT_COLLECTION TL_AIFIX_DETECTOR_IMGSZ TL_AIFIX_SEMANTIC_FULL_QUESTION
export TL_AIFIX_OTHER_VEHICLE TL_AIFIX_OTHER_MIN_CONF
export MSYS_NO_PATHCONV=1  # /models/... and container paths must reach docker / the checker unchanged

PY=backend/.venv/Scripts/python
TE=backend/data/eval/.venv-trackeval/Scripts/python
FILES="-f docker-compose.yml -f docker-compose.detrac.yml -f docker-compose.eval.yml"
OVERLAY_EXPECT=()
if [ -n "$TL_EVAL_DETECTOR_IMGSZ$TL_EVAL_TRACK_HIGH_CONF" ]; then
  FILES="$FILES -f docker-compose.eval-overlay.yml"
  [ -n "$TL_EVAL_DETECTOR_IMGSZ" ] && OVERLAY_EXPECT+=(--expect-overlay "detector_imgsz=$TL_EVAL_DETECTOR_IMGSZ")
  [ -n "$TL_EVAL_TRACK_HIGH_CONF" ] && OVERLAY_EXPECT+=(--expect-overlay "track_high_conf=$TL_EVAL_TRACK_HIGH_CONF")
fi
[ -n "$TL_VICLIP_MODE" ] && FILES="$FILES -f docker-compose.viclip.yml"
if [ "$TL_AIFIX" = 1 ]; then  # backend/scripts/aifix (lỗi 1, 2, 5, 6), on top of the API / AI overlays of this stack
  FILES="$FILES -f docker-compose.aifix.yml"
  if [ -n "$TL_VICLIP_MODE" ]; then export TL_AIFIX_AI_BASE=viclip_overlay.ai TL_AIFIX_API_BASE=viclip_overlay.app
  else export TL_AIFIX_AI_BASE=trafficlens.ai.main TL_AIFIX_API_BASE=detrac_overlay.app; fi
fi
PROJECT=${TL_EVAL_PROJECT:-trafficlens-eval}
FRESH=${TL_EVAL_FRESH:-0}
C="docker compose -p $PROJECT $FILES --profile ai-pipeline"

# README: only one stack at a time (shared ports 5432/6333/9092/8000/7077). Never touch another project's containers.
others=$(docker ps --filter label=com.docker.compose.project --format '{{.Label "com.docker.compose.project"}}' \
         | { grep '^trafficlens' || true; } | { grep -vx "$PROJECT" || true; } | sort -u | tr '\n' ' ')
[ -z "$others" ] || { echo "[LỖI] stack khác đang chạy: $others— dừng nó trước (README: chỉ một stack mỗi lúc)" >&2; exit 3; }

EXP=$(basename "$(python backend/scripts/performance.py prepare --label "$label" --vector-database qdrant \
      --dataset backend/data/eval/manifest.eval.jsonl)")
OUT=backend/data/eval/$EXP
mkdir -p "$OUT"
step() { echo "== $*"; echo "$(date -u +%FT%TZ) HEAD=$(git rev-parse HEAD) \$ $*" >> "$OUT/commands.log"; }
step "settings: TL_SAMPLE_FPS=$TL_SAMPLE_FPS TL_DETECTOR_CONFIDENCE=$TL_DETECTOR_CONFIDENCE TL_DETECTOR_WEIGHTS=$TL_DETECTOR_WEIGHTS" \
     "TL_TRACK_MIN_FRAMES=$TL_TRACK_MIN_FRAMES TL_EVAL_DETECTOR_IMGSZ=$TL_EVAL_DETECTOR_IMGSZ TL_EVAL_TRACK_HIGH_CONF=$TL_EVAL_TRACK_HIGH_CONF" \
     "TL_VICLIP_MODE=$TL_VICLIP_MODE TL_VICLIP_COLOR=$TL_VICLIP_COLOR TL_VECTOR_DIM=$TL_VECTOR_DIM TL_AIFIX=$TL_AIFIX TL_AIFIX_DETECTOR_IMGSZ=$TL_AIFIX_DETECTOR_IMGSZ" \
     "TL_QDRANT_COLLECTION=$TL_QDRANT_COLLECTION TL_SEMANTIC_MIN_SCORE=$TL_SEMANTIC_MIN_SCORE TL_VICLIP_RERANK_TOP_N=$TL_VICLIP_RERANK_TOP_N TL_AIFIX_SEMANTIC_FULL_QUESTION=$TL_AIFIX_SEMANTIC_FULL_QUESTION" \
     "TL_AIFIX_OTHER_VEHICLE=$TL_AIFIX_OTHER_VEHICLE TL_AIFIX_OTHER_MIN_CONF=$TL_AIFIX_OTHER_MIN_CONF"
printf '%s\t%s\t%s\n' "$label" "$EXP" "$*" >> backend/data/eval/experiments.tsv

if [ "$FRESH" = 1 ] && [ "$PROJECT" != trafficlens-eval ] && ! docker volume inspect "${PROJECT}_model-cache" >/dev/null 2>&1; then
  step "copy model cache trafficlens-eval_model-cache (read-only) → ${PROJECT}_model-cache"
  docker volume create --label com.docker.compose.project="$PROJECT" --label com.docker.compose.volume=model-cache \
    --label com.docker.compose.version="$(docker compose version --short)" "${PROJECT}_model-cache" >/dev/null
  docker run --rm -v trafficlens-eval_model-cache:/from:ro -v "${PROJECT}_model-cache:/to" alpine cp -a /from/. /to/
fi
if [ -n "$TL_VICLIP_MODE" ]; then  # ViCLIP-OT + its text model from the host HF cache (no 885 MB download)
  HF_HOST=$(cygpath -m "${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}")
  step "copy ViCLIP-OT + vietnamese-sbert from $HF_HOST (read-only) → ${PROJECT}_model-cache:/huggingface/hub"
  docker volume inspect "${PROJECT}_model-cache" >/dev/null 2>&1 || { echo "[LỖI] chưa có ${PROJECT}_model-cache (TL_EVAL_FRESH=1)" >&2; exit 5; }
  docker run --rm -v "$HF_HOST:/from:ro" -v "${PROJECT}_model-cache:/to" alpine sh -c \
    'mkdir -p /to/huggingface/hub && for m in models--minhnguyent546--ViCLIP-OT models--keepitreal--vietnamese-sbert; do
       [ -d /to/huggingface/hub/$m ] || cp -a /from/$m /to/huggingface/hub/; done; ls /to/huggingface/hub'
fi
step "$C --env-file performance_logs/$EXP/compose.env up -d --build"
$C --env-file "performance_logs/$EXP/compose.env" up -d --build 2>&1 | tail -3
step "wait ai healthy + api /api/state"
ready=0
for _ in $(seq 1 100); do
  if [ "$(docker inspect -f '{{.State.Health.Status}}' "${PROJECT}-ai-1" 2>/dev/null)" = healthy ] \
     && curl -sf http://localhost:8000/api/state >/dev/null; then ready=1; break; fi
  sleep 6
done
[ $ready = 1 ] || { echo "[LỖI] ai/api chưa sẵn sàng sau 10 phút: xem '$C logs ai api'" >&2; exit 1; }
if [ "$FRESH" = 1 ]; then
  step "README DETRAC steps 5-6 on the new project: alembic upgrade head + ingest_detrac_events.py"
  (cd backend && .venv/Scripts/python -X utf8 -m alembic -c scripts/detrac/alembic.ini upgrade head)
  $C exec -T api python -I /opt/detrac/ingest_detrac_events.py 2>&1 | tail -5
fi
# The simulator samples at camera.fps, stored when the camera row was created (fps = TL_SAMPLE_FPS of that time);
# TL_SAMPLE_FPS alone changes only the tracker frame rate of ai. Refuse a run where the two disagree.
step "check camera fps = TL_SAMPLE_FPS"
curl -sf http://localhost:8000/api/state | $PY -X utf8 -c "
import json, sys
fps = {c['id']: c['fps'] for c in json.load(sys.stdin)['cameras'] if c['id'] in ('DETRAC-20011', 'DETRAC-20032')}
bad = {k: v for k, v in fps.items() if v != $TL_SAMPLE_FPS}
print('camera fps', fps)
sys.exit(f'[LỖI] camera fps {bad} != TL_SAMPLE_FPS=$TL_SAMPLE_FPS: cần camera tạo ở fps này (stack/volume riêng)' if bad or len(fps) != 2 else 0)
" || { $C stop -t 30 >/dev/null 2>&1; exit 4; }

step "dump_frames.py --sample-fps $TL_SAMPLE_FPS (simulator image)"
$C run --rm --no-deps -v "$PWD/backend/scripts/eval:/opt/eval:ro" -v "$PWD/backend/data/processed/videos:/videos:ro" \
  -v "$PWD/$OUT:/out" --entrypoint python simulator -I /opt/eval/dump_frames.py --sample-fps "$TL_SAMPLE_FPS"

python backend/scripts/eval/sample_resources.py --experiment "$EXP" --project "$PROJECT" --name resources_offline \
  --seconds 3600 & SAMPLER=$!
REPROCESS=--reprocess; [ "$FRESH" = 1 ] && REPROCESS=
step "run_offline.py $REPROCESS"
$PY -X utf8 backend/scripts/eval/run_offline.py --experiment "$EXP" $REPROCESS --timeout 3000
kill $SAMPLER 2>/dev/null || true

AI_URL=http://localhost:$($C port ai 8100 | cut -d: -f2)
step "export_tracks_mot.py / eval_detection.py / eval_tracking.py / eval_reid.py ($AI_URL)"
$PY -X utf8 backend/scripts/eval/export_tracks_mot.py --experiment "$EXP" --sample-fps "$TL_SAMPLE_FPS" --ai-url "$AI_URL" \
  --qdrant-collection "$TL_QDRANT_COLLECTION" \
  || echo "[CẢNH BÁO] replay chưa khớp hoàn toàn (agreement.json)"
$PY -X utf8 backend/scripts/eval/eval_detection.py --experiment "$EXP"
$TE -X utf8 backend/scripts/eval/eval_tracking.py --experiment "$EXP"
$PY -X utf8 backend/scripts/eval/eval_reid.py --experiment "$EXP"

step "diagnose_classes.py (ai image, same TL_* and overlay)"
$C run --rm --no-deps -e TL_PERF_ENABLED=false -e TL_EVAL_GIT_HEAD="$(git rev-parse HEAD)" \
  -v "$PWD/backend/scripts/eval:/opt/backend/scripts/eval:ro" -v "$PWD/backend/data:/opt/backend/data:ro" \
  -v "$PWD/backend/data/eval:/opt/backend/data/eval" --entrypoint python ai \
  /opt/backend/scripts/eval/diagnose_classes.py --experiment "$EXP" || echo "[CẢNH BÁO] diagnose: S4 khác replay"

python backend/scripts/eval/sample_resources.py --experiment "$EXP" --project "$PROJECT" --name resources_search \
  --seconds 1800 & SAMPLER=$!
$PY -X utf8 backend/scripts/eval/eval_search.py --experiment "$EXP" --repeat 3
kill $SAMPLER 2>/dev/null || true

step "$C stop -t 30"
$C stop -t 30 2>&1 | tail -1
step "performance.py summarize + check_perf_logs.py + resources + make_report.py"
python backend/scripts/performance.py summarize "performance_logs/$EXP" | tail -2 || echo "[LỖI] summarize"
python backend/scripts/eval/check_perf_logs.py "performance_logs/$EXP" --search --expect "sample_fps=$TL_SAMPLE_FPS" \
  --expect "detector_weights=$TL_DETECTOR_WEIGHTS" --expect "detector_confidence=$TL_DETECTOR_CONFIDENCE" \
  --expect "track_min_frames=$TL_TRACK_MIN_FRAMES" "${OVERLAY_EXPECT[@]}" | tail -3 || echo "[LỖI] check_perf_logs"
python backend/scripts/eval/sample_resources.py --experiment "$EXP" --name resources_offline --summarize >/dev/null
python backend/scripts/eval/sample_resources.py --experiment "$EXP" --name resources_search --summarize >/dev/null
python backend/scripts/eval/make_report.py --experiment "$EXP"
echo "DONE $EXP"

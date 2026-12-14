# Performance experiments

Optional JSONL timing on the existing pipeline; no additional service/database and no Monitor changes.
Disabled by default (`TL_PERF_ENABLED=false`). Existing progress, retry, search, tracking and metrics
semantics are unchanged. This integration preserves the durable main pipeline recovered from the local stash. Offline evaluation is not run.

## Start an experiment (PowerShell, repository root)

```powershell
python backend/scripts/performance.py prepare --label yolo-baseline --vector-database qdrant
# Copy the printed directory into this variable:
$experiment = 'performance_logs/<printed-experiment-id>'
docker compose --env-file "$experiment/compose.env" config --quiet
docker compose --env-file "$experiment/compose.env" up -d --build
```

Run TrafficLens normally, selecting cameras/videos and Offline or Streaming in the existing UI.
Creating an experiment does not process a video or start Docker. The `up` command above is an explicit
deployment step: do it when ready to rebuild/recreate services; it has NOT been run as part of implementation.
Do not use `down -v`. Existing external deployment overrides must be reviewed before applying these
commands: the running stack may differ from the checked-in Compose files.

For Milvus, create a **new** experiment with `--vector-database milvus`, then use:

```powershell
docker compose --env-file "$experiment/compose.env" -f docker-compose.yml -f docker-compose.milvus.yml config --quiet
docker compose --env-file "$experiment/compose.env" -f docker-compose.yml -f docker-compose.milvus.yml up -d --build
```

Follow the existing Milvus overlay's port/stack isolation instructions. The experiment script never
stops a stack. `--vector-database` records your intended deployment, not a connectivity test; JSONL
implementation classes (`VectorIndex` / `MilvusVectorIndex`) identify the actual measured adapter.

To fingerprint a dataset, pass `--dataset path/to/video.mp4` or a dataset manifest when preparing.
Only its name and SHA-256 are saved. Keep the same dataset fingerprint and workload for comparisons.
For a multi-video experiment, supply a manifest of video hashes rather than a single video.

Optional Compose environment overrides (set BEFORE `up`):

```powershell
$env:TL_SAMPLE_FPS = '2'
$env:TL_AI_BATCH_SIZE = '16'
$env:TL_DEVICE = 'cpu'
# TL_DETECTOR_WEIGHTS, TL_IMAGE_EMBED_MODEL, TL_TEXT_EMBED_MODEL are also forwarded.
```

Shell environment variables override `--env-file`; clear stale `TL_PERF_ENABLED` / `TL_EXPERIMENT_ID`
variables before using the generated file. Other deployment settings must use your existing environment
files/overrides. These examples do not copy any credentials into performance logs.

Each `prepare` creates a unique directory and never overwrites an older experiment:

```
performance_logs/<id>/
  config.json
  compose.env
  api-<host>-<pid>-<unique>.jsonl
  simulator-<host>-<pid>-<unique>.jsonl
  spark-stream-<host>-<pid>-<unique>.jsonl
  ai-<host>-<pid>-<unique>.jsonl
  <writer>.runtime.json
  <writer>.health.json
  summary.csv                 # created by summarize
  summary-health.json
```

All four services bind `./performance_logs:/performance_logs`. The host directory is
`D:\Big Data\Đồ án\TrafficLens-frontend\performance_logs` in this checkout. Results survive restart
and recreate; each process start gets a new filename, with the same experiment ID until you change it.
Prepare a new ID for each code/model/configuration change. Reusing an ID deliberately appends a
session and makes its runtime snapshots visible; it does not create a clean comparison automatically.

`config.json` initially contains Git branch/commit/dirty state, diff/source hashes (including new source
files), host CPU/platform, intended vector backend and optional dataset hash. Service startup writes
effective Settings, package versions and CPU/device metadata in separate runtime snapshots;
`summarize` merges these into `config.json`. Configured model names are not weight-content hashes.
GPU hardware is a best-effort `nvidia-smi` observation for non-CPU configuration; null is unknown,
not zero GPUs. Actual camera FPS is recorded on frame creation; actual AI batch counts are also
merged by `summarize`, along with the actual observed implementation classes (detector/tracker/embedding/
vector adapter). No model is loaded or run by the experiment/summary scripts.

## Export and compare

After the workload finishes, wait at least two seconds for buffered writes, then:

```powershell
python backend/scripts/performance.py summarize "$experiment"
Import-Csv "$experiment/summary.csv" | Where-Object { $_.operation -eq 'batch' -and $_.component -eq 'ai' }
```

`summary.csv` is grouped by service, component, operation, implementation, mode, run, camera, unit
and status. It contains sample count, timed sample count, mean/P50/P95 ms, input attempts, available
frame outcome counts and throughput. Empty cells mean unavailable; zero is not substituted for unknown.
Percentiles use linear interpolation. Event IDs prevent double-counting copied JSONL lines;
Kafka replay attempts with new events are intentionally retained. An incomplete final JSONL line,
foreign experiment or invalid duration is skipped and reported in `summary-health.json`.

Throughput = input attempts / group observation wall window, from earliest start to latest completion.
It includes idle gaps and overlapping calls, does not sum parent/child durations, and is NOT unique-frame
throughput. Cross-process wall-latency groups include queue time in their observation window.
For processing throughput prefer the `ai/batch`, `spark/micro_batch` or `pipeline/frame_chunk` row,
depending on the boundary you want. Never add their rates/counters together.

`mean_processing_ms_per_frame` for AI batch rows = sum(batch durations) / sum(batch input frames).
It is amortized processing cost, NOT measured per-frame latency. Mean/P50/P95 remain batch durations.
Only `pipeline/frame_chunk` rows contain `success_frames` / `failed_frames`: these mean complete AI
response coverage / exhausted AI retries for that chunk attempt. Partial or unparseable coverage is
`unresolved_frames`. They do NOT certify searchable storage, and can count the same logical frame again
after replay. Track persistence has separate success/error rows. No lifetime unique-frame success rate
is invented from progress counters.

Compare two experiments by checking `config.json` and runtime snapshots first: same dataset, mode,
FPS, actual batch sizes, hardware/device, camera concurrency, warm/cold model state and workload.
Use matching component/operation/implementation/unit/status groups. Run IDs naturally differ; combine
raw samples if combining runs (do not average P95 values). A simple PowerShell side-by-side view:

```powershell
$a = Import-Csv 'performance_logs/<id-A>/summary.csv'
$b = Import-Csv 'performance_logs/<id-B>/summary.csv'
$a + $b | Where-Object { $_.component -eq 'ai' -and $_.operation -eq 'batch' } |
  Select-Object experiment_id, mode, run_id, samples, mean_ms, p50_ms, p95_ms, throughput_per_second, mean_processing_ms_per_frame
```

Changing service image/source without preparing a new manifest can mislabel results. The script records
host source, not the bytes of an already-built Docker image. Use a fresh build from that checkout for
comparisons. No acceptance/performance claim is made about previously running containers.

## Measurement boundaries

| Component / operation | Boundary and counting |
|---|---|
| simulator / frame_create | Successful sampled `retrieve()` through JPEG/Base64 creation; includes intervening camera progress publication. Excludes `grab()` scanning, sampling skips and playback pacing. Carries actual camera FPS. |
| simulator / kafka_enqueue | Call to bus publish, including serialization/local backpressure; NOT broker ACK. Final markers have input_count=0. |
| simulator / kafka_delivery_ack | Publish start to existing delivery callback (success/error), same-process perf_counter. Includes callback scheduling delay; image frames only. |
| pipeline / produced_to_spark_dispatch | Frame `produced_at` after JPEG to Spark driver's completed batch collect. Wall clock; combined Kafka/Spark queue/scheduling/collect time, NOT pure Kafka broker latency. |
| spark / micro_batch | foreachBatch callback entry through collect and processor return; image input count excludes final markers. Parent may return normally even if existing processor swallowed a frame/storage failure. |
| pipeline / process_run_images | Run images within one micro-batch, through existing processing/progress writes. Includes children; do not sum. |
| pipeline / finish_run | Existing final-marker handling, final track flush, AI release and completion progress. Marker is not counted as a successful image frame. |
| pipeline / frame_chunk | AI call with retries/backoff to response coverage classification; frame attempt counts. It excludes subsequent aggregation/storage. |
| ai_client / detect_attempt, retry_backoff | One HTTP/backend detect call, or one existing backoff sleep; attempts logged separately. |
| ai / batch | InferenceEngine.detect entry through decoding, lock wait, detection, tracking and descriptions. Count=input frames; includes internal children. |
| detection / detect | Detector call plus existing rider filtering for one frame. Implementation class and frame identity recorded. |
| tracking / update | Existing tracker update helper, including detection-array conversion; one sampled frame. |
| image_embedding / embed | Existing embed_images call, count=actual pending crops passed; may combine frames in a request. |
| text_embedding / embed | Engine embed_text call through vector conversion; count=text inputs. |
| ocr / read | Existing optional PlateReader.read for a selected crop, including exceptions. No event when OCR is not invoked. |
| database / read_live_runs, read_cameras, write_track | Main pipeline read scopes and track merge transaction including commit/close; SQLAlchemy dialect identifies PostgreSQL vs SQLite tests. Not every SQL statement or API query. |
| storage / persist_track | Full track sink operation, including thumbnail, linking, vector and relational persistence; parent duration and status. |
| vector_database / index, search, read_vector, update_payload | Existing adapter methods for Qdrant AND Milvus; one input request/track. Includes network/adapter overhead. |
| search / prepare, execute | Separate existing phase boundaries, including failures; execute includes search-state/history writes but outer commit occurs later. |
| search / query_total | Existing timer from prepare (when reused) or execute through ranking. Keeps existing metric boundary; excludes final state commit/HTTP serialization. Never sum with phase durations. |
| pipeline / produced_to_chunk_progress | Each frame's post-JPEG produced_at to after its chunk's existing index progress publication. Includes waiting/retries/aggregation/storage invoked by that chunk. |
| pipeline / created_to_chunk_progress | Optional sampled-frame retrieve start on simulator to same chunk endpoint. Requires the new optional timestamp; old records are not given invented timestamps. |

All local durations use `time.perf_counter()`. Cross-process intervals explicitly use wall timestamps
and reject negative/nonfinite intervals with `invalid_clock`, no numeric latency. Clocks must be aligned.
Last two boundaries are processing-progress end-to-end intervals, NOT searchable-track latency: open
tracks can remain in aggregation and existing persistence errors can be swallowed. Offline search also
waits for run completion. No extra search probe, lag poller or pipeline behavior change is introduced.
Kafka lag is not derived from video seconds/FPS: this branch has no reliable committed-offset collector.

## Operational limits and tests

- Writer queue is bounded at 8192 events/process, nonblocking enqueue, one metadata writer thread;
  buffered file writes flush at least every second and best-effort at normal interpreter exit.
- Hard process kill/power loss may lose buffered tail; no fsync durability guarantee. Writer health
  is updated periodically (`final=false` while live). Graceful close records final dropped/errors/pending counts; inspect these
  and stderr before accepting results. Disk/permission/config errors disable or lose telemetry,
  never fail business processing. No automatic disk cleanup deletes old experiments.
- Changing TL_PERF_ENABLED requires process environment update/recreate. When false no writer/file
  is opened; use the existing deployment normally. Missing/invalid experiment manifests fail open
  with a generic stderr message. Do not treat missing logs as successful zero-duration operations.
- Metadata allowlist excludes images/video/vector data, queries, SQL, response bodies and exception
  text. Runtime configuration uses an explicit allowlist and never serializes database URLs/tokens.
- No GPU utilization collector, continuous CPU/RAM collector, distributed tracing, quality evaluation,
  unique-frame ledger or P99 is added. Runtime captures configuration/hardware, not utilization.

Small tests (synthetic metadata/fake adapters, no live model/benchmark):

```powershell
.\backend\.venv\Scripts\python.exe -m pytest backend/tests/test_performance.py -q
```

## Durable main integration

On main, Spark keeps its existing executor-to-worker routing and commit relay. `spark/micro_batch`
measures that callback without collecting image bytes on the driver. Its input count comes from
existing metadata receipt iteration. Batch IDs travel as optional metadata to AI workers.
`pipeline/worker_request` measures the durable actor call. `produced_to_worker_ack` and
`created_to_worker_ack` end after output-intent drain returns; they exclude marker-only and
zero-accepted duplicate requests. The processor-progress intervals are earlier buffered progress
boundaries on this path, not proof of external storage visibility.

The main pipeline already raises AI/storage failures instead of skipping chunks; the integration
preserves that behavior. The Milvus overlay selects its vector factory in the AI worker, where
main performs indexing. `scripts/milvus/Dockerfile.ai` provides the optional Milvus SDK and entry point.
Saved source/test definitions from the stash are included. Videos, browser profiles, database backups
and generated benchmark artifacts remain local and are not shipped in Git.

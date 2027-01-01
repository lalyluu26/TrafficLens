param(
    [string]$Session = 'performance_logs/current-eval-20261231',
    [string]$SourceContainer = 'trafficlens-ai-1',
    [string]$Name = 'trafficlens-current-eval-20261231',
    [switch]$TrackingAccuracy,
    [string[]]$Videos
)
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
$sessionRoot = (Resolve-Path (Join-Path $projectRoot $Session)).Path
if (-not $sessionRoot.StartsWith($projectRoot + [IO.Path]::DirectorySeparatorChar)) {
    throw 'Session must be inside the project'
}
if (Test-Path -LiteralPath (Join-Path $sessionRoot 'predictions')) {
    throw 'Prediction output already exists. Use a new session rather than overwrite it.'
}
$info = @(docker inspect $SourceContainer | ConvertFrom-Json)[0]
if ($LASTEXITCODE -ne 0) { throw 'Cannot inspect the source AI container' }
$selected = @($info.Config.Env | Where-Object {
    $_ -match '^(TL_(AIFIX_|DUAL_|DETECTOR_|TRACK_|MOTION_|FRAME_|RIDER_|SAMPLE_|IMAGE_EMBED_|TEXT_EMBED_|DEVICE=|AI_BATCH_SIZE=)|HF_HOME=|SENTENCE_TRANSFORMERS_HOME=|TRANSFORMERS_CACHE=)'
})
$fps = '1'
$threads = 2
if ($TrackingAccuracy) {
    $fps = '5'
    $threads = 4
    $selected = @($selected | Where-Object { $_ -notmatch '^TL_(SAMPLE_FPS|DETECTOR_CONFIDENCE|AIFIX_DETECTOR_IMGSZ|DETECTOR_WEIGHTS)=' })
    $selected += @("TL_SAMPLE_FPS=$fps", 'TL_DETECTOR_CONFIDENCE=0.10', 'TL_AIFIX_DETECTOR_IMGSZ=960', 'TL_DETECTOR_WEIGHTS=/models/yolov8n.pt')
    if ($selected -notcontains 'TL_AIFIX_TRACKER_FIX=true') { throw 'Tracking overlay disabled' }
}
$selected += @('HF_HUB_OFFLINE=1', 'TRANSFORMERS_OFFLINE=1', "OMP_NUM_THREADS=$threads", "MKL_NUM_THREADS=$threads", 'PYTHONUNBUFFERED=1')
$envPath = Join-Path $sessionRoot 'inference.env'
[IO.File]::WriteAllLines($envPath, $selected, [Text.UTF8Encoding]::new($false))
$model = @($info.Mounts | Where-Object Destination -eq '/models')[0]
$encoders = Join-Path $projectRoot 'backend/data/dualbranch'
$snapshotRoot = Join-Path $sessionRoot 'snapshot'
$queries = Join-Path $sessionRoot 'queries.yaml'
if (-not (Test-Path -LiteralPath $queries)) {
    Copy-Item -LiteralPath (Join-Path $snapshotRoot 'scripts/attribute_eval/queries.yaml') -Destination $queries
}
$destination = Join-Path $sessionRoot 'predictions'
New-Item -ItemType Directory -Path $destination | Out-Null
$predictionArgs = @('run', '-d', '--name', $Name, '--network', 'none', "--cpus=$threads", '--memory=3g',
    '--env-file', $envPath,
    '--mount', "type=volume,source=$($model.Name),target=/models,readonly",
    '--mount', "type=bind,source=$encoders,target=/encoders,readonly",
    '--mount', "type=bind,source=$snapshotRoot/trafficlens,target=/app/trafficlens,readonly",
    '--mount', "type=bind,source=$snapshotRoot/scripts/aifix,target=/app/scripts/aifix,readonly",
    '--mount', "type=bind,source=$snapshotRoot/scripts/dualbranch,target=/app/scripts/dualbranch,readonly",
    '--mount', "type=bind,source=$snapshotRoot/scripts/attribute_eval,target=/app/scripts/attribute_eval,readonly",
    '--mount', "type=bind,source=$projectRoot/tools/annotation/data/images,target=/images,readonly",
    '--mount', "type=bind,source=$destination,target=/reports/predictions",
    '--mount', "type=bind,source=$queries,target=/queries.yaml,readonly",
    '--entrypoint', 'python', $info.Image,
    '/app/scripts/attribute_eval/run_current_predictions.py', '--images', '/images', '--out', '/reports/predictions',
    '--fps', $fps, '--queries', '/queries.yaml')
$provenance = @{ imageId=$info.Image; sourceContainer=$SourceContainer; name=$Name; createdAt=[DateTime]::UtcNow.ToString('o'); configurationCount=1 }
if ($Videos) {
    $predictionArgs += @('--videos') + $Videos
    $provenance['developmentVideos'] = $Videos
}
$provenance | ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $sessionRoot 'docker-provenance.json')
docker @predictionArgs
if ($LASTEXITCODE -ne 0) { throw 'Prediction container did not start' }
Write-Output "Predictions started in $Name. Progress: docker logs --tail 15 $Name"

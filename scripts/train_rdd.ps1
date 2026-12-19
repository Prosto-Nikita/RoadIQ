param([switch]$CheckCpu)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $root
$python = Join-Path $root '.venv/Scripts/python.exe'
$data = Join-Path $root 'data/rdd2022'
$archives = @(
    (Join-Path $data 'raw/RDD2022_Czech.zip'),
    (Join-Path $data 'raw/RDD2022_India.zip')
)
$prepared = Join-Path $data 'yolo-czech-india'
$config = Join-Path $prepared 'data.yaml'
$weights = Join-Path $data 'weights/yolo11n.pt'
$runs = Join-Path $root 'runs'
$env:YOLO_CONFIG_DIR = Join-Path $root 'data/ultralytics'

$process = Get-Process -Id $PID
$originalAffinity = $process.ProcessorAffinity
$originalPriority = $process.PriorityClass
$available = $originalAffinity.ToInt64()
$mask = [long]0
$threads = 0
for ($index = 0; $index -lt 64 -and $threads -lt 4; $index++) {
    $bit = [long]1 -shl $index
    if ($available -band $bit) {
        $mask = $mask -bor $bit
        $threads++
    }
}
if (!$threads) { throw 'Не удалось определить доступные логические процессоры.' }

try {
$process.ProcessorAffinity = [IntPtr]$mask
$process.PriorityClass = 'BelowNormal'
$env:OMP_NUM_THREADS = "$threads"
$env:MKL_NUM_THREADS = "$threads"
Write-Output "RoadIQ CPU: $threads logical processors, $($process.PriorityClass) priority"
if ($CheckCpu) { return }

if (!(Test-Path -LiteralPath $python)) { throw 'Не найдено окружение .venv.' }
foreach ($file in @($weights) + $archives) {
    if (!(Test-Path -LiteralPath $file)) { throw "Не найден файл $file." }
}

if (!(Test-Path -LiteralPath $config)) {
    & $python scripts/prepare_rdd.py @archives --output $prepared
    if ($LASTEXITCODE) { throw 'Подготовка разметки не завершилась.' }
}

$yolo = Join-Path $root '.venv/Scripts/yolo.exe'
if (!(Test-Path -LiteralPath $yolo)) { throw 'Не установлен Ultralytics.' }
& $yolo settings sync=false
if ($LASTEXITCODE) { throw 'Не удалось настроить локальное обучение.' }

$name = 'roadiq-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
& $yolo detect train "model=$weights" "data=$config" device=cpu epochs=5 imgsz=512 batch=8 workers=0 seed=42 "project=$runs" "name=$name"
if ($LASTEXITCODE) { throw 'Обучение завершилось с ошибкой.' }

$checkpoint = Join-Path $runs "$name/weights/best.pt"
if (!(Test-Path -LiteralPath $checkpoint)) { throw 'Не найден контрольный файл best.pt.' }
& $yolo detect val "model=$checkpoint" "data=$config" split=test device=cpu imgsz=512 batch=8 workers=0 "project=$runs" "name=$name-test"
if ($LASTEXITCODE) { throw 'Тестирование завершилось с ошибкой.' }
} finally {
    $process.ProcessorAffinity = $originalAffinity
    $process.PriorityClass = $originalPriority
}

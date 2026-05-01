# MUST Agent - Windows launcher
# Creates venv, installs deps, ensures MUST_AGENT_API_KEY exists, starts FastAPI, opens browser.

$ErrorActionPreference = 'Stop'
Set-Location -Path $PSScriptRoot

if (-not (Test-Path .venv)) {
    Write-Host "[1/3] Creating virtual environment..." -ForegroundColor Cyan
    python -m venv .venv
}

Write-Host "[2/3] Installing dependencies (first run only)..." -ForegroundColor Cyan
& .\.venv\Scripts\python.exe -m pip install --quiet --disable-pip-version-check -r backend\requirements.txt

if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
    Write-Host 'Created .env - set OPENAI_API_KEY and MUST_AGENT_API_KEY (see README).' -ForegroundColor Yellow
}

$envFile = Join-Path $PSScriptRoot '.env'
$lines = @(Get-Content $envFile -ErrorAction Stop)
$hasMust = $false
foreach ($line in $lines) {
    if ($line -match '^\s*MUST_AGENT_API_KEY\s*=\s*\S') { $hasMust = $true; break }
}
if (-not $hasMust) {
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    $bytes = New-Object byte[] 32
    $rng.GetBytes($bytes)
    $k = [Convert]::ToBase64String($bytes).Replace('+', 'x').Replace('/', 'z').Substring(0, 43)
    Add-Content -LiteralPath $envFile "`r`nMUST_AGENT_API_KEY=$k"
    Write-Host 'Generated MUST_AGENT_API_KEY in .env - open the shield icon in the UI and paste the SAME value as Backend API key.' -ForegroundColor Yellow
}

$bind = if ($env:MUST_BIND_HOST) { $env:MUST_BIND_HOST } else { '127.0.0.1' }

function Get-ListenPids([int] $localPort) {
    @(Get-NetTCPConnection -LocalPort $localPort -ErrorAction SilentlyContinue |
        Where-Object { $_.State -eq 'Listen' -and $_.OwningProcess -gt 0 } |
        Select-Object -ExpandProperty OwningProcess -Unique)
}

function Test-LocalPortAvailable([int] $localPort, [string] $bindAddr) {
    $addr = if ($bindAddr -eq '0.0.0.0') {
        [System.Net.IPAddress]::Any
    } else {
        [System.Net.IPAddress]::Parse($bindAddr)
    }
    $listener = [System.Net.Sockets.TcpListener]::new($addr, $localPort)
    try {
        $listener.Start()
        return $true
    } catch {
        return $false
    } finally {
        try { $listener.Stop() } catch { }
    }
}

$preferred = 8000
if ($env:MUST_AGENT_PORT -match '^\d+$') {
    $preferred = [int]$env:MUST_AGENT_PORT
}

if ($env:MUST_AGENT_KILL_PORT_8000 -eq '1') {
    $killPids = @(Get-ListenPids $preferred)
    if ($killPids.Count -gt 0) {
        $killList = $killPids -join ', '
        $killMsg = 'MUST_AGENT_KILL_PORT_8000=1 - stopping PID(s) on port {0}: {1}' -f $preferred, $killList
        Write-Host $killMsg -ForegroundColor Yellow
        foreach ($procId in $killPids) {
            Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
        }
        Start-Sleep -Seconds 1
    }
}

$candidatePorts = @($preferred) + (8000..8010 | Where-Object { $_ -ne $preferred })
$port = $null
foreach ($c in $candidatePorts) {
    if (Test-LocalPortAvailable $c $bind) {
        $port = $c
        break
    }
}
if (-not $port) {
    Write-Host "ERROR: No free TCP port in 8000-8010 (all in use). Close another app or set MUST_AGENT_PORT to a free port." -ForegroundColor Red
    exit 1
}
if ($port -ne $preferred) {
    Write-Host "NOTE: Port $preferred is in use - starting on $port. Open http://127.0.0.1:$port/" -ForegroundColor Yellow
}

Write-Host "[3/3] Starting backend on http://127.0.0.1:$port/ (listen $bind) - Ctrl+C to stop" -ForegroundColor Cyan
Write-Host "If no browser opens: http://127.0.0.1:$port/" -ForegroundColor DarkGray

$pythonExe = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$opener = Join-Path $PSScriptRoot 'tools\Open-BrowserWhenReady.ps1'

$browserProc = Start-Process -FilePath 'powershell.exe' -ArgumentList @(
    '-NoLogo', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-WindowStyle', 'Hidden',
    '-File', $opener, '-Port', "$port", '-BindHost', '127.0.0.1'
) -PassThru -WindowStyle Hidden

try {
    $env:MUST_BIND_HOST = $bind
    $uvicornArgs = @('-m', 'uvicorn', 'backend.main:app', '--host', $bind, '--port', "$port")
    if ($env:MUST_UVICORN_RELOAD -ne '0') {
        $uvicornArgs += '--reload'
    }
    & $pythonExe @uvicornArgs
} finally {
    Stop-Process -Id $browserProc.Id -Force -ErrorAction SilentlyContinue
}

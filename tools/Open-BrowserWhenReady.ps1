# Waits until MUST Agent /health responds, then opens the UI in a real browser.
# Do not open index.html as a file (Windows often maps .html -> Notepad).
param(
    [int]$Port = 8000,
    [string]$BindHost = '127.0.0.1'
)

$url = "http://${BindHost}:${Port}/"
$health = "http://${BindHost}:${Port}/health"

for ($i = 0; $i -lt 150; $i++) {
    Start-Sleep -Milliseconds 400
    try {
        $null = Invoke-WebRequest -Uri $health -UseBasicParsing -TimeoutSec 5
        break
    } catch {
        # still starting (or port blocked)
    }
}

# 1) COM ShellExecute — usual default browser for http:
try {
    $shell = New-Object -ComObject Shell.Application
    $null = $shell.ShellExecute($url)
    exit 0
} catch {
    # continue
}

# 2) cmd `start` — works when PowerShell's Start-Process misbehaves:
try {
    cmd.exe /c "start `"`" `"$url`""
    exit 0
} catch {
    exit 1
}

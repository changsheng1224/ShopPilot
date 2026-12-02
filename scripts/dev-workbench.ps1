#requires -Version 7.0
[CmdletBinding()]
param(
    [ValidateRange(1, 65535)] [int]$BackendPort = 8000,
    [ValidateRange(1, 65535)] [int]$FrontendPort = 5173,
    [switch]$Offline
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$webRoot = Join-Path $projectRoot 'web'
$apiUrl = "http://127.0.0.1:$BackendPort"
$webUrl = "http://127.0.0.1:$FrontendPort"

function Assert-PortAvailable([int]$Port) {
    $listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, $Port)
    try {
        $listener.ExclusiveAddressUse = $true
        $listener.Start()
    } catch [Net.Sockets.SocketException] {
        throw "端口 $Port 不可用。请选择其他端口或停止占用它的服务。"
    } finally {
        $listener.Stop()
    }
}

function Start-WorkbenchProcess([string]$File, [string[]]$Arguments, [string]$Directory, [hashtable]$Environment) {
    $info = [Diagnostics.ProcessStartInfo]::new($File)
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.WorkingDirectory = $Directory
    foreach ($argument in $Arguments) { $info.ArgumentList.Add($argument) }
    foreach ($key in $Environment.Keys) { $info.Environment[$key] = $Environment[$key] }
    return [Diagnostics.Process]::Start($info)
}

if ($BackendPort -eq $FrontendPort) { throw '后端与前端需要使用不同端口。' }
Assert-PortAvailable $BackendPort
Assert-PortAvailable $FrontendPort
if (!(Test-Path -LiteralPath (Join-Path $webRoot 'node_modules/vite/bin/vite.js'))) {
    throw '缺少 Vite。请先在源码根目录运行 npm ci --prefix web。'
}

$services = [ordered]@{}
Push-Location -LiteralPath $projectRoot
try {
    $python = poetry env info --executable
    if ($LASTEXITCODE -ne 0 -or !$python) { throw '未找到项目虚拟环境。请先运行 poetry install。' }
    $node = (Get-Command node -CommandType Application | Select-Object -First 1).Source
    & $python -m alembic upgrade head
    if ($LASTEXITCODE -ne 0) { throw '数据库迁移失败。' }

    $backendEnv = @{}
    if ($Offline) { $backendEnv['SHOPPILOT_LLM_PROVIDER'] = 'fake' }
    $services['FastAPI'] = Start-WorkbenchProcess $python @(
        '-m', 'uvicorn', 'shoppilot.api.app:create_app', '--factory', '--host', '127.0.0.1', '--port', "$BackendPort"
    ) $projectRoot $backendEnv
    $services['Vite'] = Start-WorkbenchProcess $node @(
        'node_modules/vite/bin/vite.js', '--host', '127.0.0.1', '--strictPort', '--port', "$FrontendPort"
    ) $webRoot @{ VITE_API_TARGET = $apiUrl }

    Write-Host "工作台 $webUrl  |  后端 $apiUrl  |  Ctrl+C 停止两个服务"
    while ($true) {
        foreach ($service in $services.GetEnumerator()) {
            if ($service.Value.HasExited) {
                throw "$($service.Key) 已退出，退出码 $($service.Value.ExitCode)。"
            }
        }
        Start-Sleep -Milliseconds 250
    }
} finally {
    foreach ($process in $services.Values) {
        try {
            if (!$process.HasExited) { $process.Kill($true) }
            $process.WaitForExit()
        } catch [InvalidOperationException] {
            # The child can exit between HasExited and Kill.
        } finally {
            $process.Dispose()
        }
    }
    Pop-Location
}

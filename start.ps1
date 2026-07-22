# ============================================
# 数字人舞台 - 一键启动/停止脚本
# ============================================
# 使用方法：
#   .\start.ps1              # 启动前端 + 后端
#   .\start.ps1 -TTS         # 启动前端 + 后端 + 本地 TTS
#   .\start.ps1 -Stop        # 停止所有服务
#   .\start.ps1 -Status      # 查看服务状态
#   .\start.ps1 -FrontendOnly  # 仅启动前端
#   .\start.ps1 -BackendOnly   # 仅启动后端
# ============================================

param(
    [switch]$Stop,           # 停止所有服务
    [switch]$Status,         # 查看服务状态
    [switch]$TTS,            # 启动本地 TTS 服务
    [switch]$BackendOnly,    # 仅启动后端
    [switch]$FrontendOnly    # 仅启动前端
)

$ErrorActionPreference = "Stop"
$ProjectRoot = $PSScriptRoot
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

# 端口配置
$PORT_FRONTEND = 5173
$PORT_BACKEND  = 8000
$PORT_TTS      = 9880

# ============================================
# 辅助函数：根据端口获取进程
# ============================================
function Get-ProcessByPort($port) {
    $conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    if ($conns) {
        $procIds = $conns.OwningProcess | Sort-Object -Unique
        foreach ($procId in $procIds) {
            $proc = Get-Process -Id $procId -ErrorAction SilentlyContinue
            if ($proc) { return $proc }
        }
    }
    return $null
}

# ============================================
# 停止所有服务
# ============================================
if ($Stop) {
    Write-Host ""
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host "  停止所有服务..." -ForegroundColor Cyan
    Write-Host "========================================" -ForegroundColor Cyan

    $ports = @(
        @{ Port = $PORT_FRONTEND; Name = "前端 Vite" },
        @{ Port = $PORT_BACKEND;  Name = "后端 FastAPI" },
        @{ Port = $PORT_TTS;      Name = "TTS IndexTTS-2" }
    )

    foreach ($item in $ports) {
        $proc = Get-ProcessByPort $item.Port
        if ($proc) {
            # 停止进程树（包括子进程）
            taskkill /PID $proc.Id /T /F 2>$null | Out-Null
            Write-Host "  [x] $($item.Name) (PID: $($proc.Id)) 已停止" -ForegroundColor Green
        } else {
            Write-Host "  [-] $($item.Name) 未运行" -ForegroundColor Gray
        }
    }

    Write-Host ""
    Write-Host "所有服务已停止。" -ForegroundColor Green
    exit 0
}

# ============================================
# 查看服务状态
# ============================================
if ($Status) {
    Write-Host ""
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host "  服务状态" -ForegroundColor Cyan
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host ""

    $services = @(
        @{ Port = $PORT_FRONTEND; Name = "前端 Vite";     Url = "http://localhost:$PORT_FRONTEND" },
        @{ Port = $PORT_BACKEND;  Name = "后端 FastAPI";  Url = "http://localhost:$PORT_BACKEND/docs" },
        @{ Port = $PORT_TTS;      Name = "TTS IndexTTS-2"; Url = "http://localhost:$PORT_TTS/health" }
    )

    foreach ($s in $services) {
        $proc = Get-ProcessByPort $s.Port
        if ($proc) {
            Write-Host "  [运行中] $($s.Name)  PID: $($proc.Id)  $($s.Url)" -ForegroundColor Green
        } else {
            Write-Host "  [已停止] $($s.Name)  $($s.Url)" -ForegroundColor Gray
        }
    }
    Write-Host ""
    exit 0
}

# ============================================
# 启动服务
# ============================================
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  樱落 · 数字人舞台 启动器" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

# 检查虚拟环境
if (-Not (Test-Path $VenvPython)) {
    Write-Host "错误：虚拟环境不存在 (.venv\Scripts\python.exe)" -ForegroundColor Red
    Write-Host "请先运行: .\.venv\Scripts\Activate.ps1" -ForegroundColor Yellow
    exit 1
}

# 检查 .env
if (-Not (Test-Path (Join-Path $ProjectRoot ".env"))) {
    Write-Host "警告：.env 文件不存在，请先复制 .env.example 并配置" -ForegroundColor Yellow
}

# --- 启动后端 ---
if (-Not $FrontendOnly) {
    $backendProc = Get-ProcessByPort $PORT_BACKEND
    if ($backendProc) {
        Write-Host ""
        Write-Host "[1/3] 后端已在运行 (PID: $($backendProc.Id))，跳过" -ForegroundColor Yellow
    } else {
        Write-Host ""
        Write-Host "[1/3] 启动后端 FastAPI (端口 $PORT_BACKEND)..." -ForegroundColor Yellow
        $backendDir = $ProjectRoot
        Start-Process powershell -ArgumentList "-NoExit", "-Command", @"
        $ErrorActionPreference='Stop'
        Set-Location '$backendDir'
        Write-Host '=== 后端 FastAPI ===' -ForegroundColor Cyan
        Write-Host '端口: $PORT_BACKEND  文档: http://localhost:$PORT_BACKEND/docs' -ForegroundColor Gray
        Write-Host ''
        & '$VenvPython' -m uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT_BACKEND --reload
"@
        Start-Sleep -Seconds 3
        $backendProc = Get-ProcessByPort $PORT_BACKEND
        if ($backendProc) {
            Write-Host "  后端已启动: http://localhost:$PORT_BACKEND  (PID: $($backendProc.Id))" -ForegroundColor Green
        } else {
            Write-Host "  后端启动中... 请查看新窗口日志" -ForegroundColor Yellow
        }
    }
}

# --- 启动 TTS（可选）---
if ($TTS) {
    $ttsProc = Get-ProcessByPort $PORT_TTS
    if ($ttsProc) {
        Write-Host ""
        Write-Host "[2/3] TTS 已在运行 (PID: $($ttsProc.Id))，跳过" -ForegroundColor Yellow
    } else {
        Write-Host ""
        Write-Host "[2/3] 启动 TTS IndexTTS-2 (端口 $PORT_TTS)..." -ForegroundColor Yellow
        $ttsDir = $ProjectRoot
        Start-Process powershell -ArgumentList "-NoExit", "-Command", @"
        $ErrorActionPreference='Stop'
        Set-Location '$ttsDir'
        Write-Host '=== TTS IndexTTS-2 ===' -ForegroundColor Cyan
        Write-Host '端口: $PORT_TTS  健康检查: http://localhost:$PORT_TTS/health' -ForegroundColor Gray
        Write-Host ''
        & '$VenvPython' api.py --host 0.0.0.0 --port $PORT_TTS
"@
        Start-Sleep -Seconds 2
        Write-Host "  TTS 启动中（模型加载需要时间）... 请查看新窗口日志" -ForegroundColor Yellow
    }
} else {
    Write-Host ""
    Write-Host "[2/3] TTS 跳过（使用云端服务，或加 -TTS 参数启动本地 TTS）" -ForegroundColor Gray
}

# --- 启动前端 ---
if (-Not $BackendOnly) {
    $frontendProc = Get-ProcessByPort $PORT_FRONTEND
    if ($frontendProc) {
        Write-Host ""
        Write-Host "[3/3] 前端已在运行 (PID: $($frontendProc.Id))，跳过" -ForegroundColor Yellow
    } else {
        Write-Host ""
        Write-Host "[3/3] 启动前端 Vite (端口 $PORT_FRONTEND)..." -ForegroundColor Yellow
        $frontendDir = Join-Path $ProjectRoot "frontend"
        Start-Process powershell -ArgumentList "-NoExit", "-Command", @"
        $ErrorActionPreference='Stop'
        Set-Location '$frontendDir'
        Write-Host '=== 前端 Vite ===' -ForegroundColor Cyan
        Write-Host '端口: $PORT_FRONTEND  访问: http://localhost:$PORT_FRONTEND' -ForegroundColor Gray
        Write-Host ''
        npm run dev
"@
        Start-Sleep -Seconds 4
        $frontendProc = Get-ProcessByPort $PORT_FRONTEND
        if ($frontendProc) {
            Write-Host "  前端已启动: http://localhost:$PORT_FRONTEND  (PID: $($frontendProc.Id))" -ForegroundColor Green
        } else {
            Write-Host "  前端启动中... 请查看新窗口日志" -ForegroundColor Yellow
        }
    }
}

# --- 完成提示 ---
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  启动完成！" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "  浏览器访问:  http://localhost:$PORT_FRONTEND" -ForegroundColor White
Write-Host "  API 文档:    http://localhost:$PORT_BACKEND/docs" -ForegroundColor Gray
if ($TTS) {
    Write-Host "  TTS 健康:    http://localhost:$PORT_TTS/health" -ForegroundColor Gray
}
Write-Host ""
Write-Host "  停止所有服务: .\start.ps1 -Stop" -ForegroundColor Yellow
Write-Host "  查看服务状态: .\start.ps1 -Status" -ForegroundColor Yellow
Write-Host ""

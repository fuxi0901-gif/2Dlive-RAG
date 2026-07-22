# ============================================
# 激活虚拟环境脚本（PowerShell 版）
# 使用方法：在项目根目录执行 .\activate.ps1
# ============================================

Write-Host ""
Write-Host "============================================" -ForegroundColor Cyan
Write-Host "  激活数字人项目虚拟环境" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""

# 激活虚拟环境
& "$PSScriptRoot\.venv\Scripts\Activate.ps1"

# 显示环境信息
Write-Host "Python 路径: " -NoNewline -ForegroundColor Yellow
Write-Host "$((Get-Command python).Source)" -ForegroundColor Green

Write-Host "Python 版本: " -NoNewline -ForegroundColor Yellow
python --version

Write-Host ""
Write-Host "虚拟环境已激活！退出请执行: deactivate" -ForegroundColor Cyan
Write-Host ""

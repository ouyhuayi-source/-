$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot

Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "  正在启动研究生课程知识库助手 V2 (网页版)" -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan

function Find-WorkingPython {
    $candidates = @()

    # 1. 查找新版 Python Install Manager 目录（支持 Python 3.15 等版本）
    $candidates += "$env:LOCALAPPDATA\Python\bin\python.exe"

    # 2. 查找标准安装的 Python
    foreach ($ver in @("315", "314", "313", "312", "311", "310")) {
        $candidates += "$env:LOCALAPPDATA\Programs\Python\Python$ver\python.exe"
        $candidates += "C:\Python$ver\python.exe"
    }

    # 3. 查找 PATH 中的 python（跳过 WindowsApps 空壳占位程序）
    $cmdPythons = Get-Command python -All -ErrorAction SilentlyContinue |
        Where-Object { $_.Source -and ($_.Source -notlike "*\WindowsApps\*") } |
        ForEach-Object { $_.Source }
    $candidates += $cmdPythons

    foreach ($path in ($candidates | Select-Object -Unique)) {
        if ($path -and (Test-Path $path)) {
            $verOut = & $path -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
            if ($LASTEXITCODE -eq 0 -and $verOut) {
                return @{ Path = $path; Version = $verOut.Trim() }
            }
        }
    }
    return $null
}

$pyInfo = Find-WorkingPython
if (-not $pyInfo) {
    Write-Host ""
    Write-Host "[提示] 电脑还没有安装可用的 Python。" -ForegroundColor Red
    Write-Host "请到官网下载安装 Python：https://www.python.org/downloads/" -ForegroundColor Yellow
    exit 1
}

Write-Host "[已找到 Python] 版本：$($pyInfo.Version) | 路径：$($pyInfo.Path)" -ForegroundColor Green

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "[首次运行] 正在创建独立环境 (.venv)..." -ForegroundColor Yellow
    & $pyInfo.Path -m venv .venv
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[报错] 创建虚拟环境失败。" -ForegroundColor Red
        exit 1
    }
}

# 检查 V2 核心纯 Python 依赖：pypdf 和 beautifulsoup4（bs4）
& $venvPython -c "import pypdf, bs4" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[V2 升级] 正在安装/更新纯 Python 工具包 (pypdf, beautifulsoup4)..." -ForegroundColor Yellow
    $mirrors = @(
        "https://pypi.tuna.tsinghua.edu.cn/simple",
        "https://mirrors.aliyun.com/pypi/simple",
        "https://pypi.org/simple"
    )
    $installed = $false
    foreach ($mirror in $mirrors) {
        Write-Host "尝试源：$mirror" -ForegroundColor DarkGray
        & $venvPython -m pip install -r requirements.txt -i $mirror
        if ($LASTEXITCODE -eq 0) {
            $installed = $true
            break
        }
    }
    if (-not $installed) {
        Write-Host ""
        Write-Host "[报错] 依赖安装失败，请检查网络连接（或开关一下代理软件）后重试。" -ForegroundColor Red
        exit 1
    }
}

Write-Host ""
Write-Host "[启动成功] 浏览器即将自动打开 V2 界面，使用期间请勿关闭此窗口..." -ForegroundColor Green
& $venvPython app.py

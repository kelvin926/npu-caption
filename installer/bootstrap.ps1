# Live Translator 설치 (설치 파일 LiveTranslator-<판>-Setup.exe 안에서 돈다)
# 1) 함께 든 payload.zip 을 %USERPROFILE%\.npu-caption\install-src 에 풀고
# 2) setup.ps1 (Python 3.12 확인과 설치, 가상환경, 이 PC 에 맞는 모델) 과 install.ps1 (프로그램 복사, 시작 메뉴) 을 부른다.
#   -Quiet : 묻지 않고 진행하고, 끝나도 실행하지 않는다 (자동 시험용)
param([switch]$Quiet)
$ErrorActionPreference = 'Stop'
try { $Host.UI.RawUI.WindowTitle = 'Live Translator 설치' } catch { }

function Wait-Key([string]$msg) {
    if (-not $Quiet) { Read-Host $msg | Out-Null }
}

$home_dir = if ($env:NPU_CAPTION_HOME) { $env:NPU_CAPTION_HOME } else { Join-Path $env:USERPROFILE '.npu-caption' }
$env:NPU_CAPTION_INSTALLER = '1'   # setup.ps1 이 'install.ps1 을 실행하라' 는 안내를 건너뛴다
# 설치 기록: 문제가 생기면 이 파일을 보면 된다
try {
    New-Item -ItemType Directory -Force (Join-Path $home_dir 'logs') | Out-Null
    Start-Transcript -Path (Join-Path $home_dir 'logs\install.log') -Force | Out-Null
} catch { }

try {
    $version = (Get-Content (Join-Path $PSScriptRoot 'version.txt') -ErrorAction SilentlyContinue | Select-Object -First 1)
    Write-Host ""
    Write-Host "  Live Translator $version 설치" -ForegroundColor Cyan
    Write-Host "  영어 회의를 한국어 자막으로 실시간 통역합니다. 모든 처리는 이 PC 안에서 합니다."
    Write-Host ""
    Write-Host "  이 PC 에 맞는 모델을 받습니다 (5~20GB, 인터넷 속도에 따라 10분~1시간)."
    Write-Host "  NPU 가 있는 PC 는 NPU 용 번역 모델을 변환하느라 20~40분 더 걸립니다."
    Write-Host ""

    $running = Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" |
        Where-Object { $_.CommandLine -match 'app\.main' }
    if ($running) {
        if ($Quiet) { throw "Live Translator 가 실행 중입니다. 끄고 다시 실행하세요." }
        Wait-Key "Live Translator 가 실행 중입니다. 프로그램을 끈 뒤 Enter 를 누르세요"
    }

    $src = Join-Path $home_dir 'install-src'
    if (Test-Path $src) { Remove-Item $src -Recurse -Force }
    New-Item -ItemType Directory -Force $src | Out-Null
    Expand-Archive -Path (Join-Path $PSScriptRoot 'payload.zip') -DestinationPath $src -Force
    Write-Host "[설치] 프로그램 파일을 풀었습니다: $src"

    if ($Quiet) { & (Join-Path $src 'setup.ps1') -Yes } else { & (Join-Path $src 'setup.ps1') }
    & (Join-Path $src 'install.ps1')

    Write-Host ""
    Write-Host "  설치를 마쳤습니다. 시작 메뉴의 'Live Translator' 를 누르면 됩니다." -ForegroundColor Green
    Write-Host "  작업 표시줄에 두려면 시작 메뉴에서 오른쪽 클릭한 뒤 '작업 표시줄에 고정' 을 누르세요."
    if (-not $Quiet) {
        $a = Read-Host "  지금 실행할까요? (Y/N)"
        if ($a -match '^[Yy]') {
            $lnk = Join-Path ([Environment]::GetFolderPath('Programs')) 'Live Translator.lnk'
            if (Test-Path $lnk) { Start-Process $lnk }
        }
    }
    exit 0
} catch {
    Write-Host ""
    Write-Host "  설치하지 못했습니다: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "  인터넷 연결을 확인하고 설치 파일을 다시 실행하세요. 이미 받은 것은 건너뜁니다."
    Wait-Key "  Enter 를 누르면 닫습니다"
    exit 1
}

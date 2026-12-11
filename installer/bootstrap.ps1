# Live Translator 설치 (설치 파일 LiveTranslator-<판>-Setup.exe 안에서 돈다)
# 1) 함께 든 payload.zip 을 %USERPROFILE%\.npu-caption\install-src 에 풀고
# 2) setup.ps1 (Python 3.12 확인과 설치, 가상환경, 이 PC 에 맞는 모델) 과 install.ps1 (프로그램 복사, 시작 메뉴) 을 부른다.
# 3) 끝나면 '설치 완료' 창을 띄워 바로 실행할지 묻는다 (실패하면 까닭과 설치 기록 위치를 창으로 알린다).
#   -Quiet : 묻지 않고 진행하고, 창도 띄우지 않는다 (자동 시험용)
param([switch]$Quiet)
$ErrorActionPreference = 'Stop'
try { $Host.UI.RawUI.WindowTitle = 'Live Translator 설치' } catch { }

function Wait-Key([string]$msg) {
    if (-not $Quiet) { Read-Host $msg | Out-Null }
}

# 알림 창: 콘솔 뒤에 숨지 않게 맨 위에 띄운다. 누른 단추 이름(Yes, No, OK)을 돌려준다
function Show-Box([string]$text, [string]$buttons = 'OK', [string]$icon = 'Information') {
    if ($Quiet) { return 'None' }
    try {
        Add-Type -AssemblyName System.Windows.Forms
        [System.Windows.Forms.Application]::EnableVisualStyles()
        $owner = New-Object System.Windows.Forms.Form
        $owner.TopMost = $true
        $owner.ShowInTaskbar = $false
        try {
            return [string][System.Windows.Forms.MessageBox]::Show($owner, $text, $script:box_title, $buttons, $icon)
        } finally {
            $owner.Dispose()
        }
    } catch {
        Write-Host $text   # 창을 띄울 수 없는 환경이면 콘솔에라도
        return 'None'
    }
}

$home_dir = if ($env:NPU_CAPTION_HOME) { $env:NPU_CAPTION_HOME } else { Join-Path $env:USERPROFILE '.npu-caption' }
$log = Join-Path $home_dir 'logs\install.log'
$env:NPU_CAPTION_INSTALLER = '1'   # setup.ps1 이 'install.ps1 을 실행하라' 는 안내를 건너뛴다
# 설치 기록: 문제가 생기면 이 파일을 보면 된다
try {
    New-Item -ItemType Directory -Force (Join-Path $home_dir 'logs') | Out-Null
    Start-Transcript -Path $log -Force | Out-Null
} catch { }

$version = (Get-Content (Join-Path $PSScriptRoot 'version.txt') -ErrorAction SilentlyContinue | Select-Object -First 1)
$script:box_title = "Live Translator $version 설치"

try {
    Write-Host ""
    Write-Host "  Live Translator $version 설치" -ForegroundColor Cyan
    Write-Host "  영어 회의를 한국어 자막으로 실시간 통역합니다. 모든 처리는 이 PC 안에서 합니다."
    Write-Host ""
    Write-Host "  이 PC 에 맞는 모델을 받습니다 (5~20GB, 인터넷 속도에 따라 10분~1시간)."
    Write-Host "  NPU 가 있는 PC 는 NPU 용 번역 모델을 변환하느라 20~40분 더 걸립니다."
    Write-Host ""

    # 프로그램의 '새 판 설치' 로 실행됐으면 프로그램이 스스로 끝나기를 잠시 기다린다
    $running = $null
    for ($i = 0; $i -lt 30; $i++) {
        $running = Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" |
            Where-Object { $_.CommandLine -match 'app\.main' }
        if (-not $running) { break }
        if ($i -eq 0) { Write-Host "  Live Translator 가 끝나기를 기다리는 중…" }
        Start-Sleep -Seconds 1
    }
    if ($running) {
        if ($Quiet) { throw "Live Translator 가 실행 중입니다. 끄고 다시 실행하세요." }
        Wait-Key "Live Translator 가 실행 중입니다. 프로그램을 끈 뒤 Enter 를 누르세요"
    }

    $src = Join-Path $home_dir 'install-src'
    if (Test-Path $src) { Remove-Item $src -Recurse -Force }
    New-Item -ItemType Directory -Force $src | Out-Null
    Expand-Archive -Path (Join-Path $PSScriptRoot 'payload.zip') -DestinationPath $src -Force
    Write-Host "[설치] 프로그램 파일을 풀었습니다: $src"

    # 모델은 받지 않는다: 처음 켜면 이 PC 또는 클라우드(Gemini Live)를 고르고, 이 PC 를 고를 때 그 화면에서 받는다
    if ($Quiet) { & (Join-Path $src 'setup.ps1') -Yes -SkipModels } else { & (Join-Path $src 'setup.ps1') -SkipModels }
    & (Join-Path $src 'install.ps1')

    Write-Host ""
    Write-Host "  설치를 마쳤습니다. 시작 메뉴의 'Live Translator' 를 누르면 됩니다." -ForegroundColor Green
    $answer = Show-Box ("Live Translator $version 설치를 마쳤습니다.`n`n" +
        "시작 메뉴의 'Live Translator' 로 실행할 수 있습니다.`n" +
        "처음 켜면 이 PC 에서 할지, 클라우드(Gemini Live)로 할지 고르는 화면이 나옵니다.`n" +
        "작업 표시줄에 두려면 시작 메뉴에서 오른쪽 클릭한 뒤 '작업 표시줄에 고정' 을 누르세요.`n`n" +
        "지금 실행할까요?") 'YesNo' 'Information'
    if ($answer -eq 'Yes') {
        $lnk = Join-Path ([Environment]::GetFolderPath('Programs')) 'Live Translator.lnk'
        if (Test-Path $lnk) { Start-Process $lnk }
    }
    exit 0
} catch {
    $why = $_.Exception.Message
    Write-Host ""
    Write-Host "  설치하지 못했습니다: $why" -ForegroundColor Red
    Write-Host "  인터넷 연결을 확인하고 설치 파일을 다시 실행하세요. 이미 받은 것은 건너뜁니다."
    Show-Box ("설치하지 못했습니다.`n`n$why`n`n" +
        "인터넷 연결을 확인하고 설치 파일을 다시 실행하세요. 이미 받은 것은 건너뜁니다.`n" +
        "설치 기록: $log") 'OK' 'Error' | Out-Null
    exit 1
}

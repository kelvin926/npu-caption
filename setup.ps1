# 처음 한 번: 가상환경 만들기 + 패키지 설치 + 모델 다운로드
# 가상환경, 모델은 용량이 커서 %USERPROFILE%\.npu-caption 아래에 둔다.
# 준비물: Python 3.12 64비트 (python.org 설치 파일, 'Add python.exe to PATH' 체크)
# 번역 엔진 llama.cpp(약 36MB)와 번역 모델 Gemma 4 E4B GGUF(약 5.2GB)도 받는다 (scripts\setup_dgpu.py):
#   기본 번역은 내장 GPU, 고르면 외장 NVIDIA 에서 이 엔진으로 돈다. -DGpu 는 예전 이름 그대로 받아 준다.
param([switch]$DGpu)
$ErrorActionPreference = 'Stop'
$home_dir = if ($env:NPU_CAPTION_HOME) { $env:NPU_CAPTION_HOME } else { Join-Path $env:USERPROFILE '.npu-caption' }
$venv = Join-Path $home_dir 'venv'
$py = Join-Path $venv 'Scripts\python.exe'

# PowerShell 5.1 은 python, pip 가 실패해도 멈추지 않는다: 단계마다 결과를 확인한다
function Invoke-Step([string]$what, [scriptblock]$cmd) {
    & $cmd
    if ($LASTEXITCODE) { throw "$what 실패 (코드 $LASTEXITCODE). 위의 메시지를 확인한 뒤 setup.ps1 을 다시 실행하세요 (이미 받은 것은 건너뜁니다)." }
}

if (-not (Test-Path $py)) {
    $sys_py = Get-Command python -ErrorAction SilentlyContinue
    if (-not $sys_py -or $sys_py.Source -like '*WindowsApps*') {
        throw "Python 3.12 이 설치되어 있지 않습니다. python.org 에서 64비트 설치 파일을 받아 'Add python.exe to PATH' 를 체크하고 설치하세요."
    }
    New-Item -ItemType Directory -Force $home_dir | Out-Null
    Invoke-Step '가상환경 만들기' { python -m venv $venv }
}
Invoke-Step 'pip 업데이트' { & $py -m pip install --upgrade pip }
Invoke-Step '패키지 설치' { & $py -m pip install -r (Join-Path $PSScriptRoot 'requirements.txt') }
Invoke-Step '모델 받기' { & $py (Join-Path $PSScriptRoot 'scripts\download_models.py') }
Invoke-Step '번역 엔진, 모델 준비' { & $py (Join-Path $PSScriptRoot 'scripts\setup_dgpu.py') }
Write-Host "`n설치 완료. 이어서 install.ps1 로 시작 메뉴 바로가기를 만들거나, run.bat 을 더블클릭해 바로 실행하세요."
Write-Host "(처음 실행 때 NPU 컴파일로 몇 분 걸릴 수 있습니다)"
Write-Host "번역 모델 원본(약 15GB, %USERPROFILE%\.cache\huggingface\hub\models--skt--A.X-4.0-Light)은 변환에만 쓰였습니다."
Write-Host "디스크가 부족하면 지워도 됩니다 (NPU 용 번역 모델은 이미 변환되어 있음)."

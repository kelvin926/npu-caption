# 처음 한 번: 가상환경 만들기 + 패키지 설치 + 모델 다운로드
# 가상환경·모델은 용량이 커서 %USERPROFILE%\.npu-caption 아래에 둔다.
$ErrorActionPreference = 'Stop'
$home_dir = if ($env:NPU_CAPTION_HOME) { $env:NPU_CAPTION_HOME } else { Join-Path $env:USERPROFILE '.npu-caption' }
$venv = Join-Path $home_dir 'venv'
$py = Join-Path $venv 'Scripts\python.exe'

if (-not (Test-Path $py)) {
    New-Item -ItemType Directory -Force $home_dir | Out-Null
    python -m venv $venv
}
& $py -m pip install --upgrade pip
& $py -m pip install -r (Join-Path $PSScriptRoot 'requirements.txt')
& $py (Join-Path $PSScriptRoot 'scripts\download_models.py')
Write-Host "`n설치 완료. run.bat 을 더블클릭해 실행하세요. (처음 실행 때 NPU 컴파일로 몇 분 걸릴 수 있습니다)"
Write-Host "번역 모델 원본(약 15GB)은 변환에만 쓰였습니다. 디스크가 부족하면 %USERPROFILE%\.cache\huggingface\hub 의 models--skt--A.X-4.0-Light 폴더를 지워도 됩니다."

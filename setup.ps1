# 처음 한 번 (설치 파일도 이것을 부른다): 가상환경 만들기, 패키지 설치, 이 PC 에 맞는 모델 받기
# 설치 파일은 -SkipModels 로 모델을 받지 않는다: 프로그램을 처음 켜면 나오는 처음 화면(app/welcome.py)에서
# '이 PC 에서' 를 고를 때 받는다. 클라우드(Gemini Live)를 고르는 저사양 PC 는 수 GB 를 받지 않아도 된다.
# 가상환경, 모델은 용량이 커서 %USERPROFILE%\.npu-caption 아래에 둔다.
# 준비물: Python 3.12 64비트. 없으면 물어본 뒤 설치한다 (winget, 안 되면 python.org 의 공식 설치 파일, 서명 확인)
# 번역 엔진 llama.cpp(약 36MB)와 번역 모델 Gemma 4 E4B GGUF(약 5.2GB)도 받는다 (scripts\setup_dgpu.py).
#   -Yes  : 묻지 않고 진행 (Python 설치 포함)
#   -DGpu : 예전 이름 그대로 받아 준다 (지금은 늘 준비함)
#   -SkipModels : 번역 엔진과 모델은 받지 않는다 (처음 화면에서 받음)
param([switch]$DGpu, [switch]$Yes, [switch]$SkipModels)
$ErrorActionPreference = 'Stop'
$home_dir = if ($env:NPU_CAPTION_HOME) { $env:NPU_CAPTION_HOME } else { Join-Path $env:USERPROFILE '.npu-caption' }
$venv = Join-Path $home_dir 'venv'
$py = Join-Path $venv 'Scripts\python.exe'
$PyVersion = '3.12.10'  # Windows 설치 파일이 나오는 마지막 3.12

# PowerShell 5.1 은 python, pip 가 실패해도 멈추지 않는다: 단계마다 결과를 확인한다
function Invoke-Step([string]$what, [scriptblock]$cmd) {
    & $cmd
    if ($LASTEXITCODE) { throw "$what 실패 (코드 $LASTEXITCODE). 위의 메시지를 확인한 뒤 다시 실행하세요 (이미 받은 것은 건너뜁니다)." }
}

function Find-Python312 {
    # 1) py 런처  2) 흔한 설치 위치  3) PATH 의 python (Microsoft Store 바로가기는 빼고)
    $cands = @()
    if (Get-Command py -ErrorAction SilentlyContinue) {
        try {
            $p = & py -3.12 -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $p) { $cands += "$p".Trim() }
        } catch { }
    }
    $cands += (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe')
    $cands += (Join-Path $env:ProgramFiles 'Python312\python.exe')
    $pc = Get-Command python -ErrorAction SilentlyContinue
    if ($pc -and $pc.Source -notlike '*WindowsApps*') { $cands += $pc.Source }
    foreach ($c in $cands) {
        if ($c -and (Test-Path $c)) {
            try {
                $v = & $c -c "import sys, struct; print('%d.%d-%d' % (sys.version_info[0], sys.version_info[1], struct.calcsize('P') * 8))" 2>$null
                if ("$v".Trim() -eq '3.12-64') { return $c }
            } catch { }
        }
    }
    return $null
}

function Install-Python312 {
    $ok = [bool]$Yes
    if (-not $ok) {
        $a = Read-Host "Python 3.12 (64비트) 가 없습니다. 지금 설치할까요? (Y/N)"
        $ok = $a -match '^[Yy]'
    }
    if (-not $ok) { throw "Python 3.12 64비트를 설치한 뒤 다시 실행하세요: https://www.python.org/downloads/release/python-31210/" }
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        Write-Host "winget 으로 Python 3.12 를 설치합니다..."
        & winget install --id Python.Python.3.12 -e --scope user --accept-package-agreements --accept-source-agreements
    }
    if (-not (Find-Python312)) {
        $url = "https://www.python.org/ftp/python/$PyVersion/python-$PyVersion-amd64.exe"
        $exe = Join-Path $env:TEMP "python-$PyVersion-amd64.exe"
        Write-Host "python.org 에서 Python 설치 파일을 받습니다: $url"
        $ProgressPreference = 'SilentlyContinue'   # PowerShell 5.1 은 진행 막대 때문에 매우 느리다
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest $url -OutFile $exe -UseBasicParsing
        $sig = Get-AuthenticodeSignature $exe
        if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch 'Python Software Foundation') {
            Remove-Item $exe -ErrorAction SilentlyContinue
            throw "받은 Python 설치 파일의 서명을 확인하지 못해 쓰지 않습니다."
        }
        Start-Process $exe -ArgumentList '/quiet', 'InstallAllUsers=0', 'PrependPath=1', 'Include_launcher=1', 'InstallLauncherAllUsers=0' -Wait
        Remove-Item $exe -ErrorAction SilentlyContinue
    }
}

if (-not (Test-Path $py)) {
    $sys_py = Find-Python312
    if (-not $sys_py) {
        Install-Python312
        $sys_py = Find-Python312
    }
    if (-not $sys_py) { throw "Python 3.12 64비트를 찾지 못했습니다. 설치한 뒤 다시 실행하세요." }
    Write-Host "Python: $sys_py"
    New-Item -ItemType Directory -Force $home_dir | Out-Null
    Invoke-Step '가상환경 만들기' { & $sys_py -m venv $venv }
}
Invoke-Step 'pip 업데이트' { & $py -m pip install --upgrade pip }
Invoke-Step '패키지 설치' { & $py -m pip install -r (Join-Path $PSScriptRoot 'requirements.txt') }
if ($SkipModels) {
    Write-Host "[설치] 모델은 지금 받지 않습니다. 프로그램을 처음 켜면 이 PC 또는 클라우드를 고르는 화면이 나옵니다."
} else {
    Invoke-Step '번역 엔진, 모델 준비' { & $py (Join-Path $PSScriptRoot 'scripts\setup_dgpu.py') }
    Invoke-Step '모델 받기' { & $py (Join-Path $PSScriptRoot 'scripts\download_models.py') }
}
if (-not $env:NPU_CAPTION_INSTALLER) {
    Write-Host "`n설치 완료. 이어서 install.ps1 로 시작 메뉴 바로가기를 만들거나, run.bat 을 더블클릭해 바로 실행하세요."
    Write-Host "(처음 실행 때 NPU 컴파일로 몇 분 걸릴 수 있습니다)"
}

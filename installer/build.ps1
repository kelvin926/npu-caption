# 설치 파일 만들기: dist\LiveTranslator-<판>-Setup.exe
# Windows 에 들어 있는 IExpress 로 자동 풀림 실행 파일을 만든다 (따로 설치할 도구 없음).
# 안에는 프로그램 파일(payload.zip)과 bootstrap.cmd, bootstrap.ps1 이 들어 있고, 실행하면 bootstrap 이 설치를 한다.
#   powershell -ExecutionPolicy Bypass -File .\installer\build.ps1
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$version = (Select-String -Path (Join-Path $root 'app\config.py') -Pattern '^APP_VERSION = "([^"]+)"').Matches[0].Groups[1].Value
$dist = Join-Path $root 'dist'
$stage = Join-Path $dist 'stage'
$target = Join-Path $dist "LiveTranslator-$version-Setup.exe"
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
New-Item -ItemType Directory -Force $stage | Out-Null

# 1) 프로그램 파일을 zip 으로 (IExpress 는 폴더를 담지 못한다)
$pack = Join-Path $stage 'pack'
New-Item -ItemType Directory -Force $pack | Out-Null
foreach ($d in 'app', 'scripts', 'docs') {
    robocopy (Join-Path $root $d) (Join-Path $pack $d) /E /XD __pycache__ /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "$d 복사 실패 (robocopy $LASTEXITCODE)" }
}
foreach ($f in 'setup.ps1', 'install.ps1', 'run.bat', 'requirements.txt', 'README.md') {
    Copy-Item (Join-Path $root $f) $pack
}
# Compress-Archive, ZipFile.CreateFromDirectory 모두 PowerShell 5.1 에서는 경로를 역슬래시로 넣는다:
# 항목을 하나씩 '/' 경로로 넣어 어느 도구로 풀어도 폴더가 맞게 한다
Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
$zipFile = [IO.File]::Open((Join-Path $stage 'payload.zip'), [IO.FileMode]::Create)
$zip = New-Object IO.Compression.ZipArchive($zipFile, [IO.Compression.ZipArchiveMode]::Create)
try {
    foreach ($item in Get-ChildItem $pack -Recurse -File) {
        $rel = $item.FullName.Substring($pack.Length + 1).Replace('\', '/')
        [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $item.FullName, $rel, [IO.Compression.CompressionLevel]::Optimal) | Out-Null
    }
} finally {
    $zip.Dispose()
    $zipFile.Dispose()
}
Remove-Item $pack -Recurse -Force
Copy-Item (Join-Path $PSScriptRoot 'bootstrap.cmd'), (Join-Path $PSScriptRoot 'bootstrap.ps1') $stage
Set-Content -Path (Join-Path $stage 'version.txt') -Value $version -Encoding ascii

# 2) IExpress 설정 (SED). 경로와 글은 ASCII 로만 (IExpress 는 유니코드 설정을 못 읽는다)
$sed = @"
[Version]
Class=IEXPRESS
SEDVersion=3
[Options]
PackagePurpose=InstallApp
ShowInstallProgramWindow=1
HideExtractAnimation=1
UseLongFileName=1
InsideCompressed=0
CAB_FixedSize=0
CAB_ResvCodeSigning=0
RebootMode=N
InstallPrompt=%InstallPrompt%
DisplayLicense=%DisplayLicense%
FinishMessage=%FinishMessage%
TargetName=%TargetName%
FriendlyName=%FriendlyName%
AppLaunched=%AppLaunched%
PostInstallCmd=%PostInstallCmd%
AdminQuietInstCmd=%AdminQuietInstCmd%
UserQuietInstCmd=%UserQuietInstCmd%
SourceFiles=SourceFiles
[Strings]
InstallPrompt=
DisplayLicense=
FinishMessage=
TargetName=$target
FriendlyName=Live Translator $version Setup
AppLaunched=cmd /c bootstrap.cmd
PostInstallCmd=<None>
AdminQuietInstCmd=cmd /c bootstrap.cmd -Quiet
UserQuietInstCmd=cmd /c bootstrap.cmd -Quiet
FILE0="payload.zip"
FILE1="bootstrap.cmd"
FILE2="bootstrap.ps1"
FILE3="version.txt"
[SourceFiles]
SourceFiles0=$stage\
[SourceFiles0]
%FILE0%=
%FILE1%=
%FILE2%=
%FILE3%=
"@
$sedPath = Join-Path $stage 'setup.sed'
Set-Content -Path $sedPath -Value $sed -Encoding ascii
if (Test-Path $target) { Remove-Item $target -Force }
$p = Start-Process -FilePath "$env:WINDIR\System32\iexpress.exe" -ArgumentList '/N', '/Q', $sedPath -Wait -PassThru
if (-not (Test-Path $target)) { throw "설치 파일을 만들지 못했습니다 (iexpress 코드 $($p.ExitCode))" }
Write-Host ("설치 파일: {0} ({1:N1} MB)" -f $target, ((Get-Item $target).Length / 1MB))

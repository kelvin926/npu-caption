# 프로그램을 %USERPROFILE%\.npu-caption\program 에 복사하고, 시작 메뉴에 아이콘 바로가기를 만든다.
# (setup.ps1 로 가상환경, 모델을 먼저 설치해야 한다. 코드를 고친 뒤 다시 실행하면 복사본이 갱신된다.)
#   powershell -ExecutionPolicy Bypass -File .\install.ps1
#   powershell -ExecutionPolicy Bypass -File .\install.ps1 -Desktop   # 바탕화면 바로가기도
param([switch]$Desktop)
$ErrorActionPreference = 'Stop'

$home_dir = if ($env:NPU_CAPTION_HOME) { $env:NPU_CAPTION_HOME } else { Join-Path $env:USERPROFILE '.npu-caption' }
$py = Join-Path $home_dir 'venv\Scripts\python.exe'
$pyw = Join-Path $home_dir 'venv\Scripts\pythonw.exe'
if (-not (Test-Path $pyw)) { throw "먼저 setup.ps1 을 실행해 설치하세요. ($pyw 없음)" }

$name = 'Live Translator'   # app/config.py 의 APP_NAME
$old_names = @('NPU 실시간 자막', '귀띔')   # 예전 이름들
$app_id = 'NpuCaption.RealtimeCaption'   # app/config.py 의 APP_ID 와 같아야 작업 표시줄에서 한 단추로 묶인다
$dest = Join-Path $home_dir 'program'
$src = (Resolve-Path $PSScriptRoot).Path

# 1) 프로그램 복사 (복사본 안에서 실행하면 건너뛴다)
if ($src.TrimEnd('\') -ne $dest.TrimEnd('\')) {
    New-Item -ItemType Directory -Force $dest | Out-Null
    foreach ($d in 'app', 'scripts') {
        robocopy (Join-Path $src $d) (Join-Path $dest $d) /MIR /XD __pycache__ /NFL /NDL /NJH /NJS /NP | Out-Null
        if ($LASTEXITCODE -ge 8) { throw "$d 복사 실패 (robocopy $LASTEXITCODE)" }
    }
    foreach ($f in 'run.bat', 'setup.ps1', 'install.ps1', 'requirements.txt', 'README.md') {
        Copy-Item (Join-Path $src $f) $dest -Force
    }
    Write-Host "프로그램 복사: $dest"
}

# 2) 아이콘 (app\icon.ico 가 없으면 만든다)
$ico = Join-Path $dest 'app\icon.ico'
if (-not (Test-Path $ico)) {
    & $py (Join-Path $dest 'scripts\make_icon.py') $ico | Out-Null
    if ($LASTEXITCODE -ne 0) { throw '아이콘을 만들지 못했습니다.' }
}

# 3) 바로가기: pythonw 로 콘솔 창 없이 실행, 작업 표시줄 묶음 이름(AppUserModelID) 지정
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;

[ComImport, Guid("000214F9-0000-0000-C000-000000000046"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IShellLinkW {
    void GetPath([Out, MarshalAs(UnmanagedType.LPWStr)] System.Text.StringBuilder f, int n, IntPtr fd, uint flags);
    void GetIDList(out IntPtr pidl);
    void SetIDList(IntPtr pidl);
    void GetDescription([Out, MarshalAs(UnmanagedType.LPWStr)] System.Text.StringBuilder s, int n);
    void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string s);
    void GetWorkingDirectory([Out, MarshalAs(UnmanagedType.LPWStr)] System.Text.StringBuilder s, int n);
    void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string s);
    void GetArguments([Out, MarshalAs(UnmanagedType.LPWStr)] System.Text.StringBuilder s, int n);
    void SetArguments([MarshalAs(UnmanagedType.LPWStr)] string s);
    void GetHotkey(out short k);
    void SetHotkey(short k);
    void GetShowCmd(out int c);
    void SetShowCmd(int c);
    void GetIconLocation([Out, MarshalAs(UnmanagedType.LPWStr)] System.Text.StringBuilder s, int n, out int i);
    void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string s, int i);
    void SetRelativePath([MarshalAs(UnmanagedType.LPWStr)] string s, uint r);
    void Resolve(IntPtr hwnd, uint flags);
    void SetPath([MarshalAs(UnmanagedType.LPWStr)] string s);
}

[StructLayout(LayoutKind.Sequential, Pack = 4)]
public struct NpcPropertyKey { public Guid fmtid; public uint pid; }

[StructLayout(LayoutKind.Explicit, Size = 24)]
public struct NpcPropVariant { [FieldOffset(0)] public ushort vt; [FieldOffset(8)] public IntPtr ptr; }

[ComImport, Guid("886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IPropertyStore {
    void GetCount(out uint n);
    void GetAt(uint i, out NpcPropertyKey key);
    void GetValue(ref NpcPropertyKey key, out NpcPropVariant pv);
    void SetValue(ref NpcPropertyKey key, ref NpcPropVariant pv);
    void Commit();
}

[ComImport, Guid("00021401-0000-0000-C000-000000000046")]
class NpcShellLink { }

public static class NpcShortcut {
    public static void Create(string lnk, string target, string args, string dir, string icon, string desc, string appId) {
        IShellLinkW link = (IShellLinkW)new NpcShellLink();
        link.SetPath(target);
        link.SetArguments(args);
        link.SetWorkingDirectory(dir);
        link.SetIconLocation(icon, 0);
        link.SetDescription(desc);
        IPropertyStore store = (IPropertyStore)link;
        NpcPropertyKey key = new NpcPropertyKey();
        key.fmtid = new Guid("9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3");  // System.AppUserModel.ID
        key.pid = 5;
        NpcPropVariant pv = new NpcPropVariant();
        pv.vt = 31;  // VT_LPWSTR
        pv.ptr = Marshal.StringToCoTaskMemUni(appId);
        try { store.SetValue(ref key, ref pv); store.Commit(); }
        finally { Marshal.FreeCoTaskMem(pv.ptr); }
        ((IPersistFile)link).Save(lnk, true);
    }
}
'@

# 예전 이름의 바로가기는 지운다 (이 스크립트가 만든 것만: 시작 메뉴, 바탕화면)
foreach ($old in $old_names) {
    foreach ($folder in 'Programs', 'Desktop') {
        $old_lnk = Join-Path ([Environment]::GetFolderPath($folder)) "$old.lnk"
        if (Test-Path $old_lnk) { Remove-Item $old_lnk -Force; Write-Host "예전 바로가기 정리: $old_lnk" }
    }
}
$targets = @(Join-Path ([Environment]::GetFolderPath('Programs')) "$name.lnk")
if ($Desktop) { $targets += Join-Path ([Environment]::GetFolderPath('Desktop')) "$name.lnk" }
foreach ($lnk in $targets) {
    [NpcShortcut]::Create($lnk, $pyw, '-m app.main', $dest, $ico, '영어 회의를 한국어로 실시간 통역하는 자막 + 회의 노트', $app_id)
    Write-Host "바로가기: $lnk"
}
Write-Host "`n완료. 시작 메뉴에서 '$name' 바로가기를 찾아 오른쪽 클릭한 뒤 '작업 표시줄에 고정' 을 누르면 됩니다."

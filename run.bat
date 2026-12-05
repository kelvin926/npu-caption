@echo off
rem NPU 실시간 번역 자막 실행 (더블클릭). 추가 옵션은 그대로 넘어간다: run.bat --file lecture.wav
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
if defined NPU_CAPTION_HOME (set "NPC_HOME=%NPU_CAPTION_HOME%") else (set "NPC_HOME=%USERPROFILE%\.npu-caption")
if not exist "%NPC_HOME%\venv\Scripts\python.exe" (
  echo 먼저 setup.ps1 을 실행해 설치하세요.
  pause
  exit /b 1
)
cd /d "%~dp0"
"%NPC_HOME%\venv\Scripts\python.exe" -m app.main %*
if errorlevel 1 pause

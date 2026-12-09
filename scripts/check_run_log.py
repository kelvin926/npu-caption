"""화면 없는 실행(--headless)의 출력에서 받아 적기, 한국어 번역이 나왔는지 확인한다 (CI 용).

  python scripts/check_run_log.py run.log [최소 번역 수, 기본 2] [최소 받아 적은 문장 수, 기본 2]

GitHub 의 macOS 가상 머신(3코어, 메모리 7GB)은 받아 적기 모델과 번역 모델(5GB)을 함께 올리면 메모리가 모자라
번역이 제때 끝나지 않을 때가 있어, macOS 에서는 번역 수를 0 으로 두고 엔진이 뜨는지만 따로 본다.
"""
import re
import sys

text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
need_mt = int(sys.argv[2]) if len(sys.argv) > 2 else 2
need_stt = int(sys.argv[3]) if len(sys.argv) > 3 else 2
finals = re.findall(r"^\[\d+:\d{2}\] #\d+ .+$", text, re.M)
korean = [ln for ln in re.findall(r"^\s+→ #\d+ (.+)$", text, re.M) if re.search(r"[가-힣]", ln)]
print(f"받아 적은 문장 {len(finals)}개, 한국어 번역 {len(korean)}개")
for ln in korean[:5]:
    print("  ", ln)
if len(finals) < need_stt or len(korean) < need_mt:
    sys.exit(f"부족합니다 (받아 적기 최소 {need_stt}개, 번역 최소 {need_mt}개)")

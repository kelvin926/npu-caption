"""화면 없는 실행(--headless)의 출력에서 받아 적기, 한국어 번역이 나왔는지 확인한다 (CI 용).

  python scripts/check_run_log.py run.log [최소 번역 수, 기본 2]
"""
import re
import sys

text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
need = int(sys.argv[2]) if len(sys.argv) > 2 else 2
finals = re.findall(r"^\[\d+:\d{2}\] #\d+ .+$", text, re.M)
korean = [ln for ln in re.findall(r"^\s+→ #\d+ (.+)$", text, re.M) if re.search(r"[가-힣]", ln)]
print(f"받아 적은 문장 {len(finals)}개, 한국어 번역 {len(korean)}개")
for ln in korean[:5]:
    print("  ", ln)
if len(finals) < need or len(korean) < need:
    sys.exit(f"부족합니다 (최소 {need}개)")

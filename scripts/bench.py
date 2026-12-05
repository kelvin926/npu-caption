"""WAV 파일로 VAD → Whisper → 번역 속도를 잰다.

사용법:
  python scripts/bench.py 회의.wav
  python scripts/bench.py 회의.wav --stt-device GPU.0 --mt-device NPU
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.audio_io import load_wav_16k  # noqa: E402
from app.config import VAD_PATH, Config  # noqa: E402
from app.vad import Segment, Segmenter, SileroVAD  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--stt-device")
    ap.add_argument("--mt-device")
    ap.add_argument("--no-mt", action="store_true")
    args = ap.parse_args()

    cfg = Config.load()
    if args.stt_device:
        cfg.stt_device = args.stt_device
    if args.mt_device:
        cfg.mt_device = args.mt_device

    audio = load_wav_16k(args.wav)
    print(f"오디오 길이: {audio.size / 16000:.1f}s")

    segs: list[Segment] = []
    seg = Segmenter(SileroVAD(VAD_PATH), lambda s: segs.append(s) if s.final else None,
                    cfg.vad_threshold, cfg.min_silence_ms, cfg.min_speech_ms, cfg.max_segment_s, cfg.pre_roll_ms, 0)
    t0 = time.perf_counter()
    step = 1600
    for i in range(0, audio.size, step):
        chunk = audio[i:i + step]
        seg.feed(chunk, (i + chunk.size) / 16000)
    seg.flush()
    print(f"VAD: {len(segs)}개 문장, {time.perf_counter() - t0:.2f}s")

    from app.stt import SpeechRecognizer
    t0 = time.perf_counter()
    stt = SpeechRecognizer(cfg)
    print(f"Whisper 로딩({cfg.stt_device}): {time.perf_counter() - t0:.1f}s")

    tr = None
    if not args.no_mt:
        from app.translator import Translator
        t0 = time.perf_counter()
        tr = Translator(cfg)
        print(f"번역 모델 로딩({cfg.mt_device}): {time.perf_counter() - t0:.1f}s")

    context: list[str] = []
    stt_times, mt_times = [], []
    for s in segs:
        r = stt.transcribe(s.audio)
        stt_times.append(r.seconds)
        line = f"[{s.t_start:6.1f}-{s.t_end:5.1f}s | {s.audio.size/16000:4.1f}s 음성] STT {r.seconds:.2f}s ({r.language}) {r.text}"
        print(line)
        if tr and r.text:
            ko, dt = tr.translate(r.text, context[-cfg.mt_context_segments:])
            mt_times.append(dt)
            print(f"    → 번역 {dt:.2f}s: {ko}")
            context.append(r.text)

    if stt_times:
        # 첫 호출은 워밍업이라 제외한 평균도 같이 보여준다
        warm = stt_times[1:] or stt_times
        print(f"\nSTT 평균 {sum(warm)/len(warm):.2f}s (첫 호출 {stt_times[0]:.2f}s)")
    if mt_times:
        warm = mt_times[1:] or mt_times
        print(f"번역 평균 {sum(warm)/len(warm):.2f}s (첫 호출 {mt_times[0]:.2f}s)")


if __name__ == "__main__":
    main()

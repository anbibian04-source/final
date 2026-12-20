"""동작 구간 표시 도구: 영상을 보면서 동작 시작·끝 프레임을 data/segments.csv 에 적습니다.

실행: python scripts/mark_segments.py data/raw_videos/front_kick/영상.mp4
키:  space 재생/정지 · d 다음 프레임 · a 이전 프레임 · D/A 10프레임 이동
     1 front_kick · 2 heel_kick · 3 side_lift 로 라벨 선택 (기본: 폴더 이름)
     s 시작 표시 · e 끝 표시(→ segments.csv 에 한 줄 추가) · q 종료
"""
import csv
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
SEG = ROOT / "data" / "segments.csv"


def main(video):
    video = Path(video)
    label = video.parent.name
    keys = {ord("1"): "front_kick", ord("2"): "heel_kick", ord("3"): "side_lift"}
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    i, playing, start = 0, False, None
    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = cap.read()
        if not ok:
            i = max(0, n - 1); playing = False; continue
        h = fr.shape[0]
        s = 900 / h
        fr = cv2.resize(fr, None, fx=s, fy=s)
        txt = f"frame {i}/{n-1}  label={label}  start={start}"
        cv2.putText(fr, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("mark_segments", fr)
        k = cv2.waitKey(30 if playing else 0) & 0xFF
        if k == ord("q"):
            break
        elif k == ord(" "):
            playing = not playing
        elif k == ord("d"):
            i = min(n - 1, i + 1)
        elif k == ord("a"):
            i = max(0, i - 1)
        elif k == ord("D"):
            i = min(n - 1, i + 10)
        elif k == ord("A"):
            i = max(0, i - 10)
        elif k in keys:
            label = keys[k]
        elif k == ord("s"):
            start = i
        elif k == ord("e") and start is not None:
            with open(SEG, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([video.stem, start, i, label, ""])
            print(f"추가: {video.stem},{start},{i},{label}")
            start = None
        if playing and k == 255:
            i = min(n - 1, i + 1)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main(sys.argv[1])

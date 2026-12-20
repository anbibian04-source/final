"""p1. 영상 → MediaPipe 3D 키포인트(.npz). 교수님 p1_create_raw_keypoints.py 의 추출 방식 그대로.

입력 (둘 다 가능):
  - data/youtube_urls.csv : url,class,split  (split = train | test)  → 다운로드 후 추출
  - data/raw_videos/<class>/*.mp4   (학습·검증용 영상)
  - data/test_videos/<class>/*.mp4  (직접 찍은 테스트 영상)
출력:
  - data/raw_keypoints/<class>/<영상이름>.npz
  - data/test_keypoints/<class>/<영상이름>.npz
이미 .npz 가 있으면 건너뜁니다. 영상 폴더는 GitHub 에 올리지 않습니다(.gitignore).

실행: python scripts/p1_extract_keypoints.py
"""
from pathlib import Path
import csv
import re
import sys

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
VIDEO_DIRS = {"train": DATA / "raw_videos", "test": DATA / "test_videos"}
KP_DIRS = {"train": DATA / "raw_keypoints", "test": DATA / "test_keypoints"}
URL_CSV = DATA / "youtube_urls.csv"
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}

_pose = None


def pose_model():
    global _pose
    if _pose is None:
        import mediapipe as mp
        _pose = mp.solutions.pose.Pose(
            static_image_mode=False, model_complexity=2, smooth_landmarks=True,
            enable_segmentation=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    return _pose


def extract_3d_keypoints(video_path, out_path):
    """교수님 코드와 같은 형식: rows = frame, landmark, x, -y, z, visibility."""
    model = pose_model()
    cap = cv2.VideoCapture(str(video_path))
    rows, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                rows.append([idx, i, lm.x, -lm.y, lm.z, lm.visibility])
        idx += 1
    cap.release()
    df = pd.DataFrame(rows, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, data=df.to_numpy())
    detected = df["frame"].nunique() if len(df) else 0
    print(f"  saved {out_path.relative_to(ROOT)}  (사람 검출 {detected}/{idx} 프레임)")
    return detected, idx


def safe_name(text):
    return re.sub(r"[^\w\-가-힣]+", "_", text).strip("_")[:80]


def download_youtube(url, out_dir):
    from pytubefix import YouTube
    yt = YouTube(url)
    name = safe_name(yt.title) or safe_name(url)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.mp4"
    if not path.exists():
        # 소리 있는 progressive mp4 가 있으면 그걸, 없으면 영상만 있는 mp4 (키포인트에는 소리 필요 없음)
        st = (yt.streams.filter(file_extension="mp4", progressive=True).order_by("resolution").last()
              or yt.streams.filter(file_extension="mp4", only_video=True, res="720p").first()
              or yt.streams.filter(file_extension="mp4", only_video=True).order_by("resolution").last())
        st.download(output_path=str(out_dir), filename=path.name)
        print(f"  downloaded {path.relative_to(ROOT)}")
    return path


def main():
    log = []
    # 1) YouTube 목록 다운로드
    if URL_CSV.exists():
        with open(URL_CSV, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                url = (row.get("url") or "").strip()
                if not url or url.startswith("#"):
                    continue
                split = (row.get("split") or "train").strip()
                try:
                    download_youtube(url, VIDEO_DIRS[split] / row["class"].strip())
                except Exception as e:  # 다운로드 실패도 보고서 '데이터 획득의 어려움'에 쓸 수 있게 기록
                    print(f"  [실패] {url}: {e}")
                    log.append([split, row["class"], url, "download_failed", 0, 0])

    # 2) 영상 → 키포인트
    for split in ("train", "test"):
        vdir = VIDEO_DIRS[split]
        if not vdir.exists():
            continue
        for cls_dir in sorted(p for p in vdir.iterdir() if p.is_dir()):
            for v in sorted(cls_dir.iterdir()):
                if v.suffix.lower() not in VIDEO_EXT:
                    continue
                out = KP_DIRS[split] / cls_dir.name / f"{v.stem}.npz"
                if out.exists():
                    continue
                print(f"[{split}] {cls_dir.name}/{v.name}")
                det, total = extract_3d_keypoints(v, out)
                log.append([split, cls_dir.name, v.name, "ok", det, total])

    if log:
        log_path = DATA / "extraction_log.csv"
        new = not log_path.exists()
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["split", "class", "video", "status", "detected_frames", "total_frames"])
            w.writerows(log)
        print(f"\n기록: {log_path.relative_to(ROOT)}")
    print("끝.")


if __name__ == "__main__":
    sys.exit(main())

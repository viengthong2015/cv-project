"""Video processing and multi-video face search - Topics 15 + 16.

Pipeline for each video:
  1. cv2.VideoCapture reads the video frame by frame; only every N-th frame is decoded.
  2. Optional preprocessing: resize, Gaussian denoise (Topic 6), CLAHE on Y of YCrCb (Topics 5, 11).
  3. YuNet detects faces, SFace aligns + embeds them (Topic 16).
  4. Cosine similarity with every reference photo of the person; the best one counts (best match)
     -> match % and the number of the reference photo that matched. Faces >= Possible % are saved
     with a snapshot.
  5. Matches close in time are grouped into appearances.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np
import pandas as pd

from core import faces as fc
from core import image_ops as ops
from core import stamp_ocr
from core import storage

DEFAULT_FPS = 25.0
GROUP_GAP_S = 2.0


@dataclass
class VideoInfo:
    """Basic video metadata read with cv2.VideoCapture."""
    name: str
    path: Path
    fps: float
    frame_count: int
    width: int
    height: int
    fourcc: str = ""          # codec tag, e.g. 'avc1' (H.264), 'mp4v', 'MJPG'

    @property
    def duration(self) -> float:
        """Length in seconds = frame_count / fps."""
        return self.frame_count / self.fps if self.fps else 0.0


# Codecs that web browsers can play inside an .mp4 file (H.264, VP9, AV1)
BROWSER_CODECS = {"avc1", "avc3", "h264", "x264", "vp09", "av01"}


def browser_playable(ext: str, fourcc: str) -> bool:
    """True if a browser can play this video directly (MP4 with H.264 / VP9 / AV1)."""
    return ext.lower() == ".mp4" and fourcc.strip().lower() in BROWSER_CODECS


def _fourcc_str(code: float) -> str:
    """OpenCV's numeric FOURCC -> 4-letter codec tag ('' if unknown)."""
    n = int(code or 0)
    if n <= 0:
        return ""
    s = "".join(chr((n >> (8 * i)) & 0xFF) for i in range(4))
    return s if s.isprintable() else ""


@dataclass
class SearchSettings:
    """User settings from the sidebar of the Person Search page (these are also the sidebar defaults).

    Faces in room-wide videos are often only 20-30 px. Shrinking such a video (e.g. 1024 -> 640 px)
    makes them too small for SFace to recognise, so frames up to 1280 px wide keep their full size.
    """
    frame_interval: int = 5
    min_face_size: int = 20
    process_width: int = 1280
    denoise: bool = False
    clahe: bool = False
    possible_pct: float = fc.DEFAULT_POSSIBLE_PCT


@dataclass
class VideoSearchResult:
    """Everything found in one video."""
    video: str
    matches: list[dict] = field(default_factory=list)      # faces >= possible %, with snapshots
    detections: list[dict] = field(default_factory=list)   # every detected face (score only)
    frames_processed: int = 0
    seconds: float = 0.0


def probe_video(path: Path) -> VideoInfo:
    """Open a video and read its metadata. Raises ValueError if it cannot be decoded."""
    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"cannot open video: {path.name}")
        ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError(f"cannot decode video: {path.name}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not (0 < fps < 1000):
            fps = DEFAULT_FPS
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or frame.shape[1])
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or frame.shape[0])
        if count <= 0:  # some files do not store the frame count: count by grabbing
            count = 1
            while cap.grab():
                count += 1
        return VideoInfo(path.name, path, fps, count, width, height, _fourcc_str(cap.get(cv2.CAP_PROP_FOURCC)))
    finally:
        cap.release()


def frame_to_timestamp(frame_idx: int, fps: float) -> float:
    """Topic 15: time (s) = frame index / fps."""
    return frame_idx / (fps if fps and fps > 0 else DEFAULT_FPS)


def format_timestamp(seconds: float) -> str:
    """65.34 -> '01:05.3'; 3725 -> '1:02:05.0'."""
    seconds = max(0.0, float(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    s = round(s, 1)
    if s >= 60:  # rounding 59.96 -> 60.0
        s, m = 0.0, m + 1
    if h >= 1:
        return f"{int(h)}:{int(m):02d}:{s:04.1f}"
    return f"{int(m):02d}:{s:04.1f}"


def iter_sampled_frames(path: Path, interval: int) -> Iterator[tuple[int, np.ndarray]]:
    """Topic 15: yield (frame_index, frame) for every `interval`-th frame.

    Frames in between are only grabbed (not converted), and the video is never
    loaded into memory as a whole. The capture is always released.
    """
    interval = max(1, int(interval))
    cap = cv2.VideoCapture(str(path))
    try:
        idx = 0
        while cap.grab():
            if idx % interval == 0:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    yield idx, frame
            idx += 1
    finally:
        cap.release()


def read_frame_at(path: Path, seconds: float) -> np.ndarray | None:
    """Read the single frame closest to `seconds` (used by the Lab's Video tab)."""
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(seconds)) * 1000.0)
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


def read_frame_index(path: Path, frame_idx: int) -> np.ndarray | None:
    """Read frame number `frame_idx` (None if the video has no such frame)."""
    cap = cv2.VideoCapture(str(path))
    try:
        if frame_idx < 0 or frame_idx >= int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0):
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


def preprocess_frame(frame: np.ndarray, settings: SearchSettings) -> np.ndarray:
    """Resize to the processing width, then optional Gaussian denoise and CLAHE on Y (YCrCb)."""
    out = ops.resize_to_width(frame, settings.process_width)
    if settings.denoise:
        out = ops.blur(out, "gaussian", ksize=5)
    if settings.clahe:
        out = ops.clahe_on_y(out, clip_limit=2.0, tile=8)
    return out


def search_video(info: VideoInfo, targets: np.ndarray, detector, recognizer,
                 settings: SearchSettings, snapshot_dir: Path,
                 progress_cb: Callable[[float], None] | None = None) -> VideoSearchResult:
    """Search one video for the target person (see module docstring for the steps).

    targets: (K, 128) embeddings of the person's reference photos (one (128,) vector also works).
    """
    t0 = time.perf_counter()
    res = VideoSearchResult(info.name)
    snapshot_dir = Path(snapshot_dir)
    total = max(info.frame_count, 1)
    for idx, frame in iter_sampled_frames(info.path, settings.frame_interval):
        proc = preprocess_frame(frame, settings)
        found = fc.detect_faces(detector, proc, settings.min_face_size, max_side=0)
        res.frames_processed += 1
        ts = round(frame_to_timestamp(idx, info.fps), 3)
        frame_path: Path | None = None
        stamp: str | None = None                 # date-time printed on this frame (read once, when needed)
        for j, row in enumerate(found):
            emb = fc.face_embedding(recognizer, fc.align_face(recognizer, proc, row))
            cos, ref_idx = fc.best_match(targets, emb)
            pct = round(fc.to_percent(cos), 2)
            x, y, w, h = (int(round(float(v))) for v in row[:4])
            # every detected face is logged with its box (no image), so the closest faces can be shown later
            res.detections.append({"video": info.name, "frame": idx, "time_s": ts, "score_pct": pct,
                                   "x": x, "y": y, "w": w, "h": h, "ref_no": ref_idx + 1})
            if pct < settings.possible_pct:
                continue
            snapshot_dir.mkdir(parents=True, exist_ok=True)
            if frame_path is None:
                frame_path = snapshot_dir / f"frame_{idx:06d}.jpg"
                cv2.imwrite(str(frame_path), proc, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if stamp is None:
                stamp = stamp_ocr.read_stamp(frame)
            crop = ops.resize_max_side(fc.crop_face(proc, row, margin=0.25), 160)
            crop_path = snapshot_dir / f"face_{idx:06d}_{j}.jpg"
            cv2.imwrite(str(crop_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
            res.matches.append({
                "video": info.name, "frame": idx, "time_s": ts, "timestamp": format_timestamp(ts),
                "score_pct": pct, "cosine": round(cos, 4), "x": x, "y": y, "w": w, "h": h,
                "snapshot": storage.to_rel(frame_path), "face_crop": storage.to_rel(crop_path),
                "review": "", "ref_no": ref_idx + 1, "stamp_time": stamp,
            })
        if progress_cb:
            progress_cb(min(1.0, (idx + 1) / total))
    if progress_cb:
        progress_cb(1.0)
    fill_stamp_times(res.matches)
    res.seconds = time.perf_counter() - t0
    return res


STAMP_TOL_S = 1.0        # reads of one clock differ by less than 1 s (the stamp shows whole seconds)


def fill_stamp_times(matches: list[dict]) -> None:
    """Give every match the date-time of the stamp printed in the video ('' if the video has none).

    The stamp clock runs with the video, so offset = stamp - position in the video is the same for all
    frames. A stamp shows whole seconds, so each read only says "the clock is at least this far ahead":
    the largest offset of the reads that agree with the median is used. A frame whose stamp could not be
    read still gets a time, and a misread stamp (far from the median) is ignored. If fewer than 60 % of
    the reads agree, the stamps are not trusted and no times are given.
    """
    from datetime import datetime, timedelta
    reads = [(m["time_s"], datetime.strptime(m["stamp_time"], "%Y-%m-%d %H:%M:%S"))
             for m in matches if m.get("stamp_time")]
    if not reads:
        for m in matches:
            m["stamp_time"] = ""
        return
    base = min(dt for _, dt in reads)
    offsets = np.array([(dt - base).total_seconds() - t for t, dt in reads])
    med = float(np.median(offsets))
    inliers = np.abs(offsets - med) <= STAMP_TOL_S
    if inliers.mean() < 0.6:
        for m in matches:
            m["stamp_time"] = ""
        return
    offset = float(np.max(offsets[inliers])) + 1e-6
    for m in matches:
        m["stamp_time"] = (base + timedelta(seconds=offset + float(m["time_s"]))).strftime("%Y-%m-%d %H:%M:%S")


def ref_number(value) -> int | None:
    """Reference photo number (1, 2, ...) stored with a result; None when missing (older results)."""
    try:
        n = int(float(value))
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def group_appearances(times: list[float], scores: list[float], max_gap: float = GROUP_GAP_S) -> list[dict]:
    """Group matches whose timestamps are less than `max_gap` seconds apart into appearances."""
    if len(times) == 0:
        return []
    order = np.argsort(np.asarray(times, float), kind="stable")
    groups: list[dict] = []
    for i in order:
        t, s = float(times[i]), float(scores[i])
        if groups and t - groups[-1]["end"] < max_gap:
            g = groups[-1]
            g["end"], g["best"], g["count"] = t, max(g["best"], s), g["count"] + 1
        else:
            groups.append({"start": t, "end": t, "best": s, "count": 1})
    return groups


def clip_window(time_s: float, appearances: list[dict], duration: float,
                before: float = 1.0, after: float = 2.0) -> tuple[float, float]:
    """Start/end (s) of the video clip to play for a match at `time_s`: the whole appearance that
    contains it (or just that moment), with a little time before and after, inside the video."""
    start = end = float(time_s)
    for g in appearances:
        if g["start"] <= time_s <= g["end"]:
            start, end = float(g["start"]), float(g["end"])
            break
    return max(0.0, start - before), min(float(duration), end + after)


def pick_evidence(df: pd.DataFrame, n: int = 6, min_gap: float = GROUP_GAP_S) -> pd.DataFrame:
    """The `n` best-scoring rows, skipping rows less than `min_gap` s from an already chosen row
    of the same video (so the evidence shows different moments, not 6 frames of one moment)."""
    if df.empty:
        return df.copy()
    chosen: list = []
    taken: dict[str, list[float]] = {}
    for idx, row in df.sort_values("score_pct", ascending=False, kind="stable").iterrows():
        times = taken.setdefault(str(row["video"]), [])
        if any(abs(float(row["time_s"]) - t) < min_gap for t in times):
            continue
        chosen.append(idx)
        times.append(float(row["time_s"]))
        if len(chosen) >= n:
            break
    return df.loc[chosen]


def apply_thresholds(df: pd.DataFrame, accept_pct: float, possible_pct: float) -> pd.DataFrame:
    """Keep rows with score >= possible % and add a 'status' column (accepted / review)."""
    if df.empty or "score_pct" not in df.columns:
        out = df.copy()
        out["status"] = pd.Series(dtype=object)
        return out
    out = df[df["score_pct"] >= possible_pct].copy()
    out["status"] = [fc.match_status(p, accept_pct, possible_pct) for p in out["score_pct"]]
    return out


def matches_at_thresholds(df: pd.DataFrame, accept_pct: float, possible_pct: float,
                          order: str = "desc") -> pd.DataFrame:
    """apply_thresholds() sorted by match % ('desc' = best first); a frame without columns stays empty."""
    out = apply_thresholds(df, accept_pct, possible_pct)
    if "score_pct" not in out.columns:
        return out
    return out.sort_values("score_pct", ascending=(order == "asc"), kind="stable")


def count_by_status(scores, accept_pct: float, possible_pct: float) -> tuple[int, int]:
    """Return (number accepted, number to review) for a list of match % values."""
    statuses = [fc.match_status(float(p), accept_pct, possible_pct) for p in scores]
    return statuses.count("accepted"), statuses.count("review")


def summarize_per_video(df: pd.DataFrame, accept_pct: float, possible_pct: float,
                        max_gap: float = GROUP_GAP_S, videos: list[str] | None = None,
                        detections: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per video: accepted appearances, results to review, best match %.

    If `detections` (every detected face) is given, best match % is taken from all faces,
    so a video without any match still shows how close its best face came.
    """
    names = list(dict.fromkeys(list(videos or []) + (list(df["video"]) if not df.empty else [])))
    rows = []
    for name in names:
        part = df[df["video"] == name] if not df.empty else df
        scores = part["score_pct"].tolist() if not part.empty else []
        acc = part[part["score_pct"] >= accept_pct] if not part.empty else part
        _, n_review = count_by_status(scores, accept_pct, possible_pct)
        apps = group_appearances(acc["time_s"].tolist(), acc["score_pct"].tolist(), max_gap) if not acc.empty else []
        all_scores = list(scores)
        if detections is not None and not detections.empty:
            all_scores += detections.loc[detections["video"] == name, "score_pct"].tolist()
        rows.append({"video": name, "appearances": len(apps), "to_review": n_review,
                     "best_pct": float(max(all_scores)) if all_scores else 0.0})
    return pd.DataFrame(rows, columns=["video", "appearances", "to_review", "best_pct"])

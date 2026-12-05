"""Dashboard numbers: one row per searched video (with its details), plus summaries by unit and date.

Pure pandas, no UI code, so it can be unit-tested.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from core import video_search as vs

REPORT_COLS = ["video", "title", "date", "unit_id", "lat", "lng", "duration_s", "faces", "appearances",
               "to_review", "best_pct", "first_seen_s", "status"]


def video_report(per_video: list[dict], matches: pd.DataFrame, detections: pd.DataFrame, meta: dict,
                 accept_pct: float, possible_pct: float, max_gap: float = vs.GROUP_GAP_S) -> pd.DataFrame:
    """One row per searched video.

    status = 'found' (at least one accepted appearance), 'review' (only results to review)
    or 'not_found'. best_pct comes from every detected face, first_seen_s is the start of the
    first accepted appearance (NaN if none). Videos without details use the file name as title.
    """
    names = [v["video"] for v in per_video]
    summ = vs.summarize_per_video(matches, accept_pct, possible_pct, max_gap, videos=names,
                                  detections=detections).set_index("video")
    rows = []
    for v in per_video:
        name = v["video"]
        m = meta.get(name, {})
        part = matches[(matches["video"] == name) & (matches["score_pct"] >= accept_pct)] if not matches.empty else matches
        apps = vs.group_appearances(part["time_s"].tolist(), part["score_pct"].tolist(), max_gap) if not part.empty else []
        appearances, to_review = int(summ.loc[name, "appearances"]), int(summ.loc[name, "to_review"])
        status = "found" if appearances > 0 else ("review" if to_review > 0 else "not_found")
        rows.append({
            "video": name, "title": m.get("title") or name, "date": m.get("date") or "",
            "unit_id": m.get("unit_id") or "",
            "lat": float(m["lat"]) if m.get("lat") is not None else np.nan,
            "lng": float(m["lng"]) if m.get("lng") is not None else np.nan,
            "duration_s": float(v.get("duration_s", 0.0)), "faces": int(v.get("faces", 0)),
            "appearances": appearances, "to_review": to_review, "best_pct": float(summ.loc[name, "best_pct"]),
            "first_seen_s": float(apps[0]["start"]) if apps else np.nan, "status": status,
        })
    return pd.DataFrame(rows, columns=REPORT_COLS)


def unit_summary(rep: pd.DataFrame) -> pd.DataFrame:
    """Per Unit ID: number of videos, videos with the target found / to review / not found, appearances."""
    if rep.empty:
        return pd.DataFrame(columns=["unit_id", "videos", "found", "review", "not_found", "appearances"])
    g = rep.groupby("unit_id", sort=True)
    out = pd.DataFrame({
        "videos": g.size(),
        "found": g["status"].apply(lambda s: int((s == "found").sum())),
        "review": g["status"].apply(lambda s: int((s == "review").sum())),
        "not_found": g["status"].apply(lambda s: int((s == "not_found").sum())),
        "appearances": g["appearances"].sum().astype(int),
    })
    return out.reset_index()


def date_summary(rep: pd.DataFrame) -> pd.DataFrame:
    """Per recording date: number of videos and accepted appearances (sorted by date)."""
    if rep.empty:
        return pd.DataFrame(columns=["date", "videos", "appearances"])
    g = rep.groupby("date", sort=True)
    return pd.DataFrame({"videos": g.size(), "appearances": g["appearances"].sum().astype(int)}).reset_index()


# ---------------------------------------------------------------- tracking map
SIGHTING_COLS = ["order", "video", "title", "unit_id", "date", "start_time", "lat", "lng", "t_start", "t_end",
                 "best_pct", "status", "frame", "face_crop", "snapshot", "detected_at", "ref_no", "time_source"]


def _seconds(hms: str | None) -> float | None:
    """'08:30:15' -> 30615.0 (None if empty or invalid)."""
    try:
        h, m, *s = str(hms).split(":")
        return int(h) * 3600 + int(m) * 60 + (float(s[0]) if s else 0.0)
    except (ValueError, AttributeError):
        return None


def sightings(matches: pd.DataFrame, meta: dict, accept_pct: float, possible_pct: float,
              statuses: tuple[str, ...] = ("accepted", "review"), max_gap: float = vs.GROUP_GAP_S) -> pd.DataFrame:
    """One row per sighting of the person, in time order (order = 1, 2, 3, ...).

    A sighting = matches in one video less than `max_gap` s apart. Its status is 'accepted' if any of its
    matches is accepted, else 'review'. The best match gives frame / face_crop / snapshot / ref_no (the
    reference photo that matched; None for results of the older one-photo version). If the video has a
    recording date and start time, detected_at = date + start time + position in the video ('' otherwise).
    The date-time printed in the video (match column 'stamp_time', read by core/stamp_ocr.py) is preferred:
    time_source = 'stamp', 'start_time' or ''.
    """
    shown = vs.apply_thresholds(matches, accept_pct, possible_pct) if not matches.empty else pd.DataFrame()
    rows = []
    for name, part in (shown.groupby("video", sort=False) if not shown.empty else []):
        part = part.sort_values("time_s", kind="stable")
        m = meta.get(name, {})
        start_s = _seconds(m.get("start_time"))
        groups, cur = [], []
        for _, r in part.iterrows():
            if cur and float(r["time_s"]) - float(cur[-1]["time_s"]) >= max_gap:
                groups.append(cur)
                cur = []
            cur.append(r)
        if cur:
            groups.append(cur)
        for g in groups:
            status = "accepted" if any(r["status"] == "accepted" for r in g) else "review"
            if status not in statuses:
                continue
            best = max(g, key=lambda r: float(r["score_pct"]))
            t0, t1 = float(g[0]["time_s"]), float(g[-1]["time_s"])
            detected, source = "", ""
            stamp = str(g[0].get("stamp_time", "") or "") if "stamp_time" in g[0] else ""
            if stamp and stamp != "nan":
                detected, source = stamp, "stamp"
            elif m.get("date") and start_s is not None:
                detected = (datetime.fromisoformat(m["date"]) + timedelta(seconds=start_s + t0)).strftime("%Y-%m-%d %H:%M:%S")
                source = "start_time"
            rows.append({
                "video": name, "title": m.get("title") or name, "unit_id": m.get("unit_id") or "",
                "date": m.get("date") or "", "start_time": m.get("start_time") or "",
                "lat": float(m["lat"]) if m.get("lat") is not None else np.nan,
                "lng": float(m["lng"]) if m.get("lng") is not None else np.nan,
                "t_start": t0, "t_end": t1, "best_pct": float(best["score_pct"]), "status": status,
                "frame": int(best.get("frame", 0) or 0), "face_crop": str(best.get("face_crop", "") or ""),
                "snapshot": str(best.get("snapshot", "") or ""), "detected_at": detected,
                "ref_no": vs.ref_number(best.get("ref_no")), "time_source": source,
                "_key": ((detected[:10], _seconds(detected[11:]) or 0.0, name) if detected else
                         (m.get("date") or "9999-12-31", (start_s or 0.0) + t0, name)),
            })
    if not rows:
        return pd.DataFrame(columns=SIGHTING_COLS)
    rows.sort(key=lambda r: r["_key"])
    for i, r in enumerate(rows, start=1):
        r["order"] = i
        del r["_key"]
    return pd.DataFrame(rows, columns=SIGHTING_COLS)


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Great-circle distance between two points in km."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lng2 - lng1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2 * 6371.0088 * np.arcsin(np.sqrt(a)))


def spread_points(s: pd.DataFrame, step_deg: float = 0.00025) -> pd.DataFrame:
    """plot_lat / plot_lng: sightings at the same place are spread on a small spiral (a few metres)
    so every marker can be clicked; the first one stays exactly on the place."""
    out = s.copy()
    seen: dict[tuple, int] = {}
    plat, plng = [], []
    for lat, lng in zip(out["lat"], out["lng"]):
        if pd.isna(lat) or pd.isna(lng):
            plat.append(np.nan)
            plng.append(np.nan)
            continue
        k = seen.get((round(lat, 6), round(lng, 6)), 0)
        seen[(round(lat, 6), round(lng, 6))] = k + 1
        if k == 0:
            plat.append(float(lat))
            plng.append(float(lng))
        else:
            ang, rad = np.radians(137.5 * k), step_deg * np.sqrt(k)
            plat.append(float(lat + rad * np.sin(ang)))
            plng.append(float(lng + rad * np.cos(ang) / max(np.cos(np.radians(lat)), 1e-6)))
    out["plot_lat"], out["plot_lng"] = plat, plng
    return out


def movement_summary(s: pd.DataFrame) -> dict:
    """Number of sightings and places, distance between consecutive places, first and last time."""
    geo = s.dropna(subset=["lat", "lng"])
    places = {(round(a, 5), round(b, 5)) for a, b in zip(geo["lat"], geo["lng"])}
    dist = 0.0
    pts = list(zip(geo["lat"], geo["lng"]))
    for (a1, b1), (a2, b2) in zip(pts, pts[1:]):
        dist += haversine_km(a1, b1, a2, b2)
    label = lambda r: r["detected_at"] or f"{r['date'] or '–'} · {vs.format_timestamp(r['t_start'])}"  # noqa: E731
    return {"sightings": int(len(s)), "places": len(places), "distance_km": dist,
            "first": label(s.iloc[0]) if len(s) else None, "last": label(s.iloc[-1]) if len(s) else None}


def key_findings(rep: pd.DataFrame) -> dict:
    """Numbers for the 'key findings' sentences of the dashboard."""
    found = rep[rep["status"] == "found"]
    best = rep.loc[rep["best_pct"].idxmax()] if not rep.empty else None
    first = None
    if not found.empty:
        first = found.assign(_d=found["date"].replace("", "9999-99-99")).sort_values(["_d", "first_seen_s"]).iloc[0]
    return {
        "videos": int(len(rep)),
        "found": int(len(found)),
        "review": int((rep["status"] == "review").sum()),
        "appearances": int(rep["appearances"].sum()) if not rep.empty else 0,
        "best_title": None if best is None else best["title"],
        "best_pct": None if best is None else float(best["best_pct"]),
        "first_title": None if first is None else first["title"],
        "first_date": None if first is None else first["date"],
        "first_time_s": None if first is None else float(first["first_seen_s"]),
        "units_found": sorted({u for u in found["unit_id"] if u}),
    }

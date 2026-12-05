"""Shared UI for faces: pick a face in an uploaded photo, register it permanently, analyse it,
and use a face (registered or not) as the search target. Used by Reference Face and Person Search."""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from core import face_registry as reg
from core import faces as fc
from core import features as feat
from core import image_ops as ops
from core import storage
from i18n import t
from ui import common as ui


# ---------------------------------------------------------------- pick a face in a photo
def photo_face_picker(key: str) -> dict | None:
    """Upload a photo, detect every face (numbered) and let the user choose one.

    Returns {img, faces, idx, row, name, data, file_key} for the chosen face, or None.
    """
    ss = st.session_state
    up = st.file_uploader(t("ref.upload"), type=storage.IMAGE_TYPES,
                          key=f"{key}_up_{ss.get(f'{key}_gen', 0)}_{ss.uploader_gen}", help=t("ref.upload_help"))
    img = ui.read_uploaded_image(up)
    if img is None:
        return None
    file_key = f"{up.file_id}-{up.size}"
    if ss.get(f"{key}_file") != file_key:          # detect once per photo, not on every click
        with st.spinner(t("ref.detecting")):
            ss[f"{key}_faces"] = fc.detect_faces(fc.get_detector(), img)
        ss[f"{key}_file"] = file_key
        ss[ui.lkey(f"{key}_choice")] = 1
    faces: np.ndarray = ss[f"{key}_faces"]
    if len(faces) == 0:
        st.warning(t("ref.no_face"))
        return None
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.image(ui.rgb(fc.draw_face_boxes(img, faces)), caption=t("ref.boxes_caption", n=len(faces)),
                 width="stretch")
    with right:
        st.markdown(f"**{t('ref.pick')}**")
        per_row = 4
        for start in range(0, len(faces), per_row):
            cols = st.columns(per_row)
            for i, row in enumerate(faces[start:start + per_row], start=start + 1):
                cols[i - start - 1].image(ui.rgb(fc.crop_face(img, row)), width="stretch",
                                          caption=t("ref.thumb", n=i, s=f"{row[14]:.2f}"))
        if len(faces) > 1:
            choice = st.radio(t("ref.choose"), options=list(range(1, len(faces) + 1)), key=ui.lkey(f"{key}_choice"),
                              format_func=lambda i: t("ref.face_n", n=i), horizontal=True)
        else:
            choice = 1
            st.caption(t("ref.one_face"))
    idx = int(choice) - 1
    return {"img": img, "faces": faces, "idx": idx, "row": faces[idx], "name": up.name,
            "data": up.getvalue(), "file_key": file_key}


def embed(sel: dict) -> tuple[np.ndarray, np.ndarray]:
    """(aligned 112x112 BGR face, normalized 128-number embedding) of the chosen face."""
    rec = fc.get_recognizer()
    aligned = fc.align_face(rec, sel["img"], sel["row"])
    return aligned, fc.face_embedding(rec, aligned)


def _stored(sel: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """(aligned face, embedding, 320 px crop, stored photo path) of the chosen face."""
    aligned, emb = embed(sel)
    photo = reg.save_photo(sel["data"], sel["name"])
    crop = ops.resize_max_side(fc.crop_face(sel["img"], sel["row"], margin=0.25), 320)
    return aligned, emb, crop, photo


def register_selected(sel: dict, face_id: str, name: str = "", lat: float | None = None,
                      lng: float | None = None, origin: str = "register", details: dict | None = None) -> dict:
    """Store the photo and the chosen face permanently as a new person. Raises ValueError for a bad Face ID."""
    aligned, emb, crop, photo = _stored(sel)
    return reg.register_face(face_id, emb, crop, aligned, photo, list(sel["row"][:4]), name=name,
                             lat=lat, lng=lng, source_name=sel["name"], origin=origin, details=details)


def add_selected_photo(sel: dict, face_id: str) -> dict:
    """Add the chosen face as one more reference photo of a registered person.

    Raises ValueError('face_not_found' / 'photo_already_added')."""
    aligned, emb, crop, photo = _stored(sel)
    return reg.add_photo(face_id, emb, crop, aligned, photo, list(sel["row"][:4]), source_name=sel["name"])


# ---------------------------------------------------------------- search target
def set_target_from_face(face: dict) -> None:
    """Use a registered person (all reference photos) as the person to search for.

    refs[i] is the aligned face of photo #i+1 (None if its file is missing), so it matches the
    embedding rows and the 'ref_no' of the results.
    """
    refs = []
    for p in reg.photos_of(face):
        img = cv2.imread(str(reg.abs_path(p["aligned"]))) if p.get("aligned") else None
        refs.append(ui.rgb(img) if img is not None else None)
    st.session_state.target = {
        "embeddings": reg.face_vectors(face), "refs": refs,
        "aligned": next((r for r in refs if r is not None), None),
        "face_id": face["face_id"], "name": face.get("name", ""),
        "source": reg.cover(face).get("source_name", ""), "face_no": 0,
    }


def set_target_from_selection(sel: dict) -> None:
    """Use a face picked in an uploaded photo (not registered) as the person to search for."""
    aligned, emb = embed(sel)
    rgb = ui.rgb(aligned)
    st.session_state.target = {"embeddings": emb.reshape(1, -1), "refs": [rgb], "aligned": rgb, "face_id": "",
                               "name": "", "source": sel["name"], "face_no": sel["idx"] + 1}


def target_vectors(target: dict) -> np.ndarray:
    """(K, 128) embeddings of the search target (also for a target saved by the older one-photo version)."""
    vecs = target.get("embeddings")
    if vecs is None:
        vecs = target.get("embedding")
    return np.atleast_2d(np.asarray(vecs, np.float32))


def target_label(target: dict) -> str:
    """'Name (F-0003)', 'F-0003', or 'face 2 in photo.jpg' for a face that is not registered."""
    if target.get("face_id"):
        return reg.display_name({"face_id": target["face_id"], "name": target.get("name", "")})
    return t("ps.unregistered", n=target.get("face_no", 1), file=target.get("source", ""))


# ---------------------------------------------------------------- registered faces as cards
def face_cards(faces: list[dict], key: str, actions: list[tuple[str, str, callable]], per_row: int = 4,
               current: str | None = None) -> None:
    """Grid of registered faces. actions = [(label, icon, callback(face_id)), ...] -> one button each."""
    for start in range(0, len(faces), per_row):
        for col, f in zip(st.columns(per_row), faces[start:start + per_row]):
            with col.container(border=True):
                c = reg.cover(f).get("crop")
                crop = cv2.imread(str(reg.abs_path(c))) if c else None
                if crop is not None:
                    st.image(ui.rgb(crop), width="stretch")
                n = len(reg.photos_of(f))
                st.markdown(f"**{f.get('name') or t('ref.unnamed')}**  \n`{f['face_id']}` · {t('ref.n_photos', n=n)}")
                loc = (f" · :material/location_on: {f['lat']:.4f}, {f['lng']:.4f}"
                       if f.get("lat") is not None and f.get("lng") is not None else "")
                st.caption(f"{f.get('created_at', '')[:10]}{loc}")
                for label, icon, cb in actions:
                    st.button(label, icon=icon, key=f"{key}_{label}_{f['face_id']}", width="stretch",
                              type="primary" if f["face_id"] == current else "secondary",
                              on_click=cb, args=(f["face_id"],))


# ---------------------------------------------------------------- what the computer sees (★ topics 16, 3, 5, 2, 9)
def face_analysis(img: np.ndarray, row: np.ndarray, aligned_rgb: np.ndarray, embedding: np.ndarray, number: int) -> None:
    """Aligned face + embedding (16), face histogram before/after CLAHE (3, 5), template matching (2, 9)."""
    st.markdown(f"#### {t('ref.analysis')}")
    crop = fc.crop_face(img, row, margin=0.0)
    gray_crop = ops.to_gray(crop)
    c1, c2, c3 = st.columns(3, gap="large")
    with c1:
        ui.topic_badges([16], star=(16,))
        st.image(aligned_rgb, caption=t("ref.aligned"), width=160)
        st.caption(t("ref.embedding_caption"))
        st.bar_chart(pd.DataFrame({t("ref.embedding_value"): embedding}), height=160)
    with c2:
        ui.topic_badges([3, 5], star=(3, 5))
        clahe_crop = ops.apply_clahe(gray_crop, clip_limit=2.0, tile=4)
        a, b = st.columns(2)
        a.image(gray_crop, caption=t("ref.before_clahe"), width="stretch")
        b.image(clahe_crop, caption=t("ref.after_clahe"), width="stretch")
        st.line_chart(pd.DataFrame({t("ref.before_clahe"): ops.gray_histogram(gray_crop),
                                    t("ref.after_clahe"): ops.gray_histogram(clahe_crop)}),
                      height=180, x_label=t("chart.intensity"), y_label=t("chart.pixels"))
    with c3:
        ui.topic_badges([2, 9], star=(2, 9))
        scale = min(1.0, 900 / max(img.shape[:2]))
        small = ops.resize_max_side(img, 900)
        tpl = ops.resize_max_side(crop, max(8, int(max(crop.shape[:2]) * scale)))
        res = feat.template_match(ops.to_gray(small), ops.to_gray(tpl), "TM_CCOEFF_NORMED")
        found = np.zeros((1, 15), np.float32)
        found[0, :4] = [res.top_left[0], res.top_left[1], res.size[0], res.size[1]]
        st.image(ui.rgb(fc.draw_face_boxes(small, found, colors=[fc.STATUS_COLORS["accepted"]],
                                           labels=[str(number)], landmarks=False)),
                 caption=t("ref.template_caption", s=f"{res.score:.3f}"), width="stretch")
        st.caption(t("ref.template_note"))

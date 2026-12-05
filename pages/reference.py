"""Page 2 - Reference Face: grid of the registered people (stored permanently) + register new ones.

A person (Face ID) can have several reference photos. Each tile has a ⋮ menu: view photos (+ remove one),
view details (+ edit name / location), search this person, add a photo to this person, delete.
The actions open dialogs, so the grid itself stays compact.
"""
from __future__ import annotations

from datetime import datetime

import cv2
import numpy as np
import streamlit as st

from core import face_registry as reg
from core import faces as fc
from core import image_ops as ops
from i18n import t
from ui import common as ui
from ui import faces_ui as fu
from ui import tiles
from ui.map_picker import map_markers
from ui.person import GENDERS, address_text, person_form, village_location
from ui.video_form import clear_form

ui.require_shell("pages/reference.py")  # run inside app.py (language, sidebar, state)

ss = st.session_state
PER_ROW = 5
PER_STRIP = 6          # photo thumbnails per row in the "View photos" dialog
ACTIONS = ["view", "details", "search", "add_photo", "delete"]

ui.page_header("ref.title", "ref.intro", [16, 2, 3, 5, 9], star=(16, 2, 3, 5, 9))
if not ui.require_models():
    st.stop()

if flash := ss.pop("ref_flash", None):
    st.toast(flash, icon=":material/check:")
request = ss.pop("ref_dialog", None)          # (action, face_id) asked by another dialog
faces = reg.faces_list()
by_id = {f["face_id"]: f for f in faces}


def labels() -> dict[str, str]:
    return {"view": t("ref.view_photos"), "details": t("tile.details"), "search": t("ref.search_person"),
            "add_photo": t("ref.add_photo"), "delete": t("tile.delete")}


def fmt_dt(iso: str | None, with_time: bool = False) -> str:
    try:
        d = datetime.fromisoformat(iso or "")
    except ValueError:
        return "–"
    return d.strftime("%d/%m/%Y %H:%M" if with_time else "%d/%m/%Y")


@st.cache_data(show_spinner=False, max_entries=512)
def _crop_jpeg(path: str, mtime: float) -> bytes | None:
    img = cv2.imread(path)
    if img is None:
        return None
    ok, buf = cv2.imencode(".jpg", ops.resize_max_side(img, 360), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else None


def crop_jpeg(photo: dict) -> bytes | None:
    """Thumbnail of one reference photo entry (for a person: crop_jpeg(reg.cover(face)))."""
    p = reg.abs_path(photo["crop"]) if photo.get("crop") else None
    return _crop_jpeg(str(p), p.stat().st_mtime) if p and p.is_file() else None


def reopen(action: str, face_id: str) -> None:
    """Close this dialog and open another one for the same face."""
    ss["ref_dialog"] = (action, face_id)
    st.rerun()


def search_person(face_id: str) -> None:
    fu.set_target_from_face(reg.load_faces()[face_id])
    st.switch_page("pages/search.py")


def refresh_target(face_id: str) -> None:
    """If this person is the current search target, rebuild it so the next search uses the current photos."""
    if (ss.target or {}).get("face_id") == face_id:
        fresh = reg.load_faces().get(face_id)
        if fresh:
            fu.set_target_from_face(fresh)


def action_buttons(face_id: str, other: str) -> None:
    """[View photos | View details] + [Add photo] + [Search this person] at the bottom of a dialog."""
    c1, c2, c3 = st.columns(3)
    if c1.button(labels()[other], icon=tiles.MENU_ICONS[other], width="stretch", key=f"refdlg_to_{other}"):
        reopen(other, face_id)
    if c2.button(t("ref.add_photo"), icon=tiles.MENU_ICONS["add_photo"], width="stretch", key=f"refdlg_add_{other}"):
        reopen("add_photo", face_id)
    if c3.button(t("ref.search_person"), icon=":material/person_search:", type="primary", width="stretch",
                 key=f"refdlg_search_{other}"):
        search_person(face_id)


# ---------------------------------------------------------------- dialogs
def _pick_photo(face_id: str, i: int) -> None:
    ss[f"refdlg_pi_{face_id}"] = i


def view_dialog(face_id: str) -> None:
    """All reference photos of the person: a strip of thumbnails, the chosen one large, remove it."""
    f = by_id[face_id]
    photos = reg.photos_of(f)
    sel = min(int(ss.get(f"refdlg_pi_{face_id}", 0)), len(photos) - 1)
    st.markdown(f"**{t('ref.f.photos')} ({len(photos)})**")
    for start in range(0, len(photos), PER_STRIP):
        for i, col in enumerate(st.columns(PER_STRIP, gap="small"), start=start):
            if i >= len(photos):
                break
            with col:                                 # square thumbs, so the buttons below line up
                st.markdown(tiles.thumb_html(tiles.jpeg_uri(crop_jpeg(photos[i])), "face"), unsafe_allow_html=True)
                st.button(t("ref.photo_no", k=i + 1), key=f"refdlg_pick_{i}", width="stretch",
                          type="primary" if i == sel else "secondary", on_click=_pick_photo, args=(face_id, i))
    p = photos[sel]
    left, right = st.columns([3, 1], gap="medium")
    with left.container(key="refdlg_photo"):          # CSS keeps the photo within the screen height
        photo = cv2.imread(str(reg.abs_path(p["photo"]))) if p.get("photo") else None
        if photo is None:
            st.info(t("ref.photo_missing"))
        else:
            box = np.zeros((1, 15), np.float32)
            box[0, :4] = (p.get("box") or [0, 0, 0, 0])[:4]
            drawn = fc.draw_face_boxes(photo, box, colors=[fc.STATUS_COLORS["accepted"]], landmarks=False)
            st.image(ui.rgb(ops.resize_max_side(drawn, 1400)), caption=p.get("source_name") or None, width="stretch")
    with right:
        st.markdown(f"**{t('ref.photo_no', k=sel + 1)}**")
        crop = crop_jpeg(p)
        if crop:
            st.image(crop, caption=t("ref.crop"), width="stretch")
        aligned = cv2.imread(str(reg.abs_path(p["aligned"]))) if p.get("aligned") else None
        if aligned is not None:
            st.image(ui.rgb(aligned), caption=t("ref.aligned"), width=112)
        last = len(photos) == 1
        if st.button(t("ref.remove_photo"), icon=":material/delete:", width="stretch", key="refdlg_rm_photo",
                     disabled=last, help=t("ref.err.last_photo") if last else None):
            reg.delete_photo(face_id, sel)
            refresh_target(face_id)
            ss[f"refdlg_pi_{face_id}"] = 0
            ss["ref_flash"] = t("ref.photo_removed", k=sel + 1, who=reg.display_name(f))
            reopen("view", face_id)
    action_buttons(face_id, "details")


def details_dialog(face_id: str) -> None:
    f = by_id[face_id]
    has_loc = f.get("lat") is not None and f.get("lng") is not None
    left, right = st.columns([1, 3], gap="medium")
    with left:
        crop = crop_jpeg(reg.cover(f))
        if crop:
            st.image(crop, width="stretch")
    with right:
        origin = f.get("origin") or "register"
        d = reg.person_details(f)
        rows = [
            (t("ref.person_name"), tiles.esc(f.get("name") or t("ref.unnamed"))),
            (t("ref.face_id"), f'<b class="fs-unit">{tiles.esc(face_id)}</b>'),
            (t("ref.birth_date"), fmt_dt(d["birth_date"]) if d["birth_date"] else "–"),
            (t("ref.gender"), tiles.esc(t(f"ref.gender.{d['gender']}")) if d["gender"] in GENDERS else "–"),
            (t("ref.nationality"), tiles.esc(d["nationality"] or "–")),
            (t("ref.address"), tiles.esc(address_text(d))),
            (t("ref.f.photos"), str(len(reg.photos_of(f)))),
            (t("ref.f.created"), fmt_dt(f.get("created_at"), with_time=True)),
            (t("ref.f.source"), tiles.esc(reg.cover(f).get("source_name") or "–")),
            (t("ref.f.origin"), tiles.esc(t(f"ref.origin.{origin}") if origin in ("register", "search") else origin)),
            (t("col.location"), f"{f['lat']:.5f}, {f['lng']:.5f}" if has_loc else "–"),
        ]
        st.markdown(tiles.facts_html(rows), unsafe_allow_html=True)
        if has_loc:
            map_markers([{"lat": float(f["lat"]), "lng": float(f["lng"]), "color": "#B8892B",
                          "label": reg.display_name(f)}], key="refdlg_map", height=170)
    action_buttons(face_id, "view")
    with st.expander(t("ref.edit"), icon=":material/edit:"):
        details = person_form(f"ref_edit_{face_id}", f)
        new_name = reg.full_name(details["first_name"], details["last_name"])
        lat, lng = village_location(details, f"ref_edit_map_{face_id}", keep=(f.get("lat"), f.get("lng")))
        if st.button(t("meta.save_changes"), icon=":material/save:", key=f"refdlg_save_{face_id}"):
            reg.update_face(face_id, name=new_name, lat=lat, lng=lng, **details)
            if (ss.target or {}).get("face_id") == face_id:
                ss.target["name"] = new_name
            ss["ref_flash"] = t("meta.saved")
            st.rerun()


def delete_dialog(face_id: str) -> None:
    who = reg.display_name(by_id[face_id])
    st.write(t("ref.delete_text", who=who))
    c1, c2 = st.columns(2)
    if c1.button(t("ref.delete_confirm"), type="primary", icon=":material/delete:", width="stretch",
                 key="refdlg_del_yes"):
        reg.delete_face(face_id)
        if (ss.target or {}).get("face_id") == face_id:
            ss.target = None
        ss["ref_flash"] = t("ref.deleted", who=who)
        st.rerun()
    if c2.button(t("tile.cancel"), width="stretch", key="refdlg_del_no"):
        st.rerun()


def add_photo_dialog(face_id: str) -> None:
    """Add one more reference photo to a person: photo -> choose the face -> similarity check -> add."""
    f = by_id[face_id]
    who = reg.display_name(f)
    pk = tiles.item_key("addp", face_id)               # own uploader / choice state per person
    st.caption(t("ref.add_photo_note"))
    sel = fu.photo_face_picker(pk)
    if sel is None:
        return
    aligned, emb = fu.embed(sel)
    refs = reg.face_vectors(f)
    best = fc.to_percent(fc.best_match(refs, emb)[0]) if len(refs) else 100.0
    ok = True
    with st.container(border=True):
        c1, c2 = st.columns([1, 4], gap="medium")
        c1.image(ui.rgb(aligned), caption=t("ref.aligned"), width=112)
        with c2:
            st.markdown(f"**{t('ref.sim_title')}**")
            st.markdown("  \n".join(t("ref.sim_item", k=i + 1, s=f"{fc.to_percent(fc.cosine_similarity(r, emb)):.1f}")
                                     for i, r in enumerate(refs)))
            if best < ss.accept_pct:
                st.warning(t("ref.sim_warn", who=who, s=f"{best:.1f}", a=f"{ss.accept_pct:.0f}"))
                ok = st.checkbox(t("ref.sim_confirm"), key=f"{pk}_ok_{sel['file_key']}_{sel['idx']}")
        if st.button(t("ref.add_photo_btn"), type="primary", icon=tiles.MENU_ICONS["add_photo"], disabled=not ok,
                     key=f"{pk}_btn"):
            try:
                fu.add_selected_photo(sel, face_id)
            except ValueError as err:
                st.error(t(f"ref.err.{err}"))
            else:
                n = len(reg.photos_of(reg.load_faces()[face_id]))
                refresh_target(face_id)
                ss[f"{pk}_gen"] = ss.get(f"{pk}_gen", 0) + 1      # empty uploader next time
                ss[f"refdlg_pi_{face_id}"] = n - 1                # show the new photo
                ss["ref_flash"] = t("ref.photo_added", who=who, n=n)
                reopen("view", face_id)


def add_dialog() -> None:
    """Register a new face: photo -> choose the face -> name, Face ID, location -> Person Search."""
    st.caption(t("ref.register_note"))
    sel = fu.photo_face_picker("reg")
    if sel is None:
        return
    ss.setdefault("reg_fid", reg.next_face_id())
    with st.container(border=True):
        st.markdown(f"**{t('ref.person_info')}**")
        details = person_form("regp", {})
        c1, c2 = st.columns([2, 3], gap="large")
        with c1:
            face_id = st.text_input(t("ref.face_id"), key="reg_fid", max_chars=30, help=t("ref.face_id_help"))
        with c2:
            lat, lng = village_location(details, "reg_map")
        if st.button(t("ref.register_btn"), type="primary", icon=":material/how_to_reg:"):
            try:
                rec = fu.register_selected(sel, face_id, lat=lat, lng=lng, details=details)
            except ValueError as err:
                st.error(t(f"ref.err.{err}", fid=face_id))
            else:
                fu.set_target_from_face(rec)
                for k in ("reg_fid",):
                    ss.pop(k, None)                           # empty form + new Face ID next time
                clear_form("regp")
                ss["reg_gen"] = ss.get("reg_gen", 0) + 1      # empty uploader
                ss["_ps_flash"] = t("ref.registered", who=reg.display_name(rec))
                st.switch_page("pages/search.py")             # next step: Person Search
    aligned, emb = fu.embed(sel)
    fu.face_analysis(sel["img"], sel["row"], ui.rgb(aligned), emb, sel["idx"] + 1)


def open_action(action: str, face_id: str | None) -> None:
    if action == "add":
        tiles.open_dialog(t("ref.register_title"), ":material/add_a_photo:", add_dialog)
    elif face_id not in by_id:
        return
    elif action == "view":
        tiles.open_dialog(reg.display_name(by_id[face_id]), ":material/image:", view_dialog, face_id)
    elif action == "add_photo":
        tiles.open_dialog(t("ref.add_photo_title", who=reg.display_name(by_id[face_id])),
                          tiles.MENU_ICONS["add_photo"], add_photo_dialog, face_id)
    elif action == "details":
        clear_form(f"ref_edit_{face_id}")                 # the edit form starts from the stored values
        tiles.open_dialog(t("tile.details"), ":material/info:", details_dialog, face_id)
    elif action == "search":
        search_person(face_id)
    elif action == "delete":
        tiles.open_dialog(t("ref.delete_title"), ":material/delete:", delete_dialog, face_id, width="small")


# ---------------------------------------------------------------- one tile
def draw_tile(f: dict) -> str | None:
    is_target = f["face_id"] == (ss.target or {}).get("face_id")
    badges = [("fid", f["face_id"]), ("count", t("ref.n_photos", n=len(reg.photos_of(f))))]
    if is_target:
        badges.append(("target", t("ref.target_badge")))
    meta = [fmt_dt(f.get("created_at"))]
    if f.get("lat") is not None and f.get("lng") is not None:
        meta.append(f'<i class="fs-pin" title="{tiles.esc(t("ref.has_location"))}">{tiles.PIN_SVG}</i>')
    text = tiles.text_html(f.get("name") or t("ref.unnamed"), meta, muted_title=not f.get("name"))
    thumb = tiles.thumb_html(tiles.jpeg_uri(crop_jpeg(reg.cover(f))), "face", badges, "target" if is_target else "")
    return tiles.tile(tiles.item_key("f", f["face_id"]), thumb, text, ACTIONS, labels())


# ---------------------------------------------------------------- page
if not faces:
    with st.container(border=True, key="ref_empty", horizontal_alignment="center"):
        st.markdown(f"**{t('ref.none_registered')}**", text_alignment="center")
        st.caption(t("ref.empty"), text_alignment="center")
        add_clicked = st.button(t("ref.add"), icon=":material/add_a_photo:", type="primary", key="ref_add_empty")
    if add_clicked or (request and request[0] == "add"):
        open_action("add", None)
    st.stop()

st.caption(t("ref.summary", n=len(faces), p=sum(len(reg.photos_of(f)) for f in faces)))
f1, f2 = st.columns([4, 1.4], vertical_alignment="bottom")
query = f1.text_input(t("ref.filter_text"), key="ref_q", placeholder=t("ref.filter_text_ph")).strip().lower()
add_clicked = f2.button(t("ref.add"), icon=":material/add_a_photo:", type="primary", width="stretch", key="ref_add")
items = [f for f in faces if not query or query in " ".join(
    [f.get("name", ""), f["face_id"], *reg.person_details(f).values()]).lower()]

if not items:
    st.info(t("ref.no_match"))
chosen = tiles.grid(items, PER_ROW, draw_tile)

if add_clicked:
    open_action("add", None)
elif chosen:
    open_action(chosen[0], chosen[1]["face_id"])
elif request:
    open_action(*request)

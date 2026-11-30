"""Presentation page - the project slides inside the app.

Used when the app runs online (e.g. Streamlit Community Cloud). On this computer the
🎤 Presentation button opens the slides in their own browser tab instead (ui/presentation.py).
"""
from __future__ import annotations

import streamlit as st

from i18n import t
from ui import common as ui
from ui import presentation as pres

ui.require_shell("pages/presentation.py")  # run inside app.py (language, sidebar, state)

st.title(t("nav.presentation"))
st.caption(t("pres.hint"))
# 16:9 frame like the slides, never taller than the window (the slides scale themselves inside it)
st.html("<style>[data-testid='stMain'] iframe { aspect-ratio: 16 / 9; height: auto !important; "
        "max-height: calc(100vh - 11rem); }</style>")
if (pres.PRESENTATION_DIR / "index.html").is_file():
    pres.show_slides()
else:
    st.info(t("msg.presentation_missing"))

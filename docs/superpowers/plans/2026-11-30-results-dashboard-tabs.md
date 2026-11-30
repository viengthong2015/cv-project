# Results and Dashboard in Tabs — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Results and Dashboard become a short header + tabs (one topic per tab), so each page is clean and easy to navigate.

**Architecture:** One shared helper `ui.page_tabs` draws translated `st.tabs` with `key` + `on_change="rerun"` (lazy: only the open tab's code runs), remembers the open tab per page in session state (survives reruns, page switches and language changes) and returns the open tab's id and container. The pages move their existing blocks into tab branches; `tracking_section` and `show_evidence` get a `title` flag so a tab does not repeat its own heading.

**Tech Stack:** Python, Streamlit ≥ 1.57 (`st.tabs` key/default/on_change exist in 1.57 and 1.67), pandas, pytest (`.venv/Scripts/python.exe -m pytest`), Playwright (global Python) for the browser check.

**Spec:** `docs/superpowers/specs/2026-11-30-results-dashboard-tabs-design.md`

## Global Constraints

- Only Streamlit APIs present in 1.57 (requirements say `streamlit>=1.57`).
- Lazy tabs: `on_change="rerun"`; content runs only for the open tab.
- Every new string in `i18n/en.json` and `i18n/lo.json` with identical keys/placeholders; "results" in Lao = ຜົນຮັບ (never ຜົນລັບ). Reuse existing Lao terms (ແຜນທີ່ຕິດຕາມ, ຄລິບທີ່ພົບ, ການປາກົດຕົວ, ຍອມຮັບ, ອາດຈະກົງ).
- Look = existing theme tokens in `ui/common.py` (`--fs-ink`, `--fs-indigo`, `--fs-gold`, `--fs-line`, `--fs-muted`); no new colours, no shadows/gradients, no all-caps labels.
- No search history; no new numbers; Person Search page unchanged; the histogram appears only in Results › Matching settings.
- Browser checks only on the scratchpad copy (port 8610); never write to the user's `data/`.
- No commits unless the user asks.

## Review Focus

1. Switching language while a later tab is open → the same tab stays open (Task 4 check 3).
2. Dashboard filters that exclude every video → the warning shows under the header, no tab crashes (Task 4 check 4).
3. No search yet (empty results) → Results and Dashboard show their existing empty state, no tabs (Task 4 check 5).
4. Clicking a review button or a table row inside Results › Review matches → page reruns on the same tab with the selection kept (Task 4 check 2).
5. Old results without `ref_no` / without face boxes → Review matches and Evidence clips still render (covered by existing `vs.ref_number` tests; Task 4 runs on old-format data first).

---

### Task 1: Shared tab helper + tab styling

**Files:**
- Modify: `ui/common.py` (new `page_tabs`, `tab_default`; CSS in `APP_CSS`)
- Test: create `tests/test_common_tabs.py`

**Interfaces:**
- Produces:
  - `ui.tab_default(ids: list[str], stored: str | None, fallback: str) -> str` — `stored` if it is in `ids`, else `fallback` if in `ids`, else `ids[0]`.
  - `ui.page_tabs(page: str, sections: list[tuple[str, str, str]]) -> tuple[str, DeltaGenerator]` — `sections = [(id, label, icon), ...]`; draws `st.tabs([f"{icon} {label}"...], key=lkey(f"{page}_tabs"), default=<label of tab_default(...)>, on_change="rerun")`; the open tab id is stored in `st.session_state[f"p_{page}_tab"]`; returns `(open_id, container_of_open_tab)`.

- [ ] **Step 1: Write the failing test**

```python
from ui import common as ui

def test_tab_default_keeps_a_known_tab_and_falls_back():
    ids = ["overview", "map", "clips"]
    assert ui.tab_default(ids, "map", "overview") == "map"
    assert ui.tab_default(ids, "gone", "overview") == "overview"
    assert ui.tab_default(ids, None, "nope") == "overview"
```

- [ ] **Step 2: Run** `.venv/Scripts/python.exe -m pytest tests/test_common_tabs.py -q` — Expected: FAIL (`tab_default` missing)
- [ ] **Step 3: Implement `tab_default`, `page_tabs` and the CSS** — tab bar: labels 1.02rem, ink colour for the open tab, muted for others, 3px indigo underline on the open tab (`[data-baseweb="tab-highlight"]`), 1px `--fs-line` base line, 18px gap below the bar.
- [ ] **Step 4: Run** the same command — Expected: PASS

---

### Task 2: Results page — header + 4 tabs

**Files:**
- Modify: `pages/results.py`, `ui/evidence.py` (`show_evidence(..., title: bool = True)`), `i18n/en.json`, `i18n/lo.json`

**Interfaces:**
- Consumes: Task 1 `ui.page_tabs`.

- [ ] **Step 1: Restructure `pages/results.py`**
  - Empty state unchanged (info + link + delete).
  - Header (always): `t("res.head_search", who=…, when=…, v=…)` from `summary` and `t("res.head_counts", a=…, p=…, acc=…, rev=…)` from `vs.count_by_status(matches["score_pct"], accept, possible)` (use `ss.accept_pct` / `ss.possible_pct`), shown as one `fs-note` line.
  - Tabs `ui.page_tabs("res", …)`: `matches` (:material/fact_check:), `settings` (:material/tune:), `appearances` (:material/timeline:), `data` (:material/download:).
  - **matches:** filters + table + selected result (today's code) or, without matches, `show_evidence(..., title=False)`.
  - **settings:** `ui.threshold_controls("results", det_scores)`, the "below search" info, histogram + note.
  - **appearances:** per-video table + bar chart (today's right column) and the appearances table + note.
  - **data:** Export CSV (same columns as today) and `delete_zone()`.
- [ ] **Step 2: i18n** (en / lo): `res.tab.matches` "Review matches" / "ກວດຜົນທີ່ກົງກັນ", `res.tab.settings` "Matching settings" / "ການຕັ້ງຄ່າການຈັບຄູ່", `res.tab.appearances` "Appearances" / "ການປາກົດຕົວ", `res.tab.data` "Export & data" / "ສົ່ງອອກ ແລະ ຂໍ້ມູນ", `res.head_search {who} {when} {v}`, `res.head_counts {a} {p} {acc} {rev}`, `res.data_note` (what Export / Delete do).
- [ ] **Step 3: Run** `.venv/Scripts/python.exe -m pytest -q` and `py_compile pages/results.py ui/evidence.py` — Expected: all PASS

---

### Task 3: Dashboard — header + 5 tabs

**Files:**
- Modify: `pages/dashboard.py`, `ui/tracking.py` (`tracking_section(..., title: bool = True)`), `i18n/en.json`, `i18n/lo.json`

**Interfaces:**
- Consumes: Task 1 `ui.page_tabs`, Task 2 `show_evidence(..., title=False)`.

- [ ] **Step 1: Restructure `pages/dashboard.py`**
  - Header (always, bordered container `key="dash_head"`): cover face (`target_face.jpg`), `dash.searched_for`, `t("dash.head_meta", when=…, v=…, n=summary target n_refs or 1)`, small strip of `data/results/ref_*.jpg` when more than one, "New search" link; then filters + thresholds caption (today's code). Filter-empty warning + `st.stop()` stay above the tabs.
  - Tabs `ui.page_tabs("dash", …)`: `overview` (:material/insights:), `map` (:material/map:), `clips` (:material/movie:), `charts` (:material/bar_chart:), `videos` (:material/table_rows:).
  - **overview:** the 6 cards, key findings inside a bordered container, then `t("dash.where_found")` list: one row per video with status dot, title, date, Unit ID, appearances, best % (from `rep`).
  - **map:** `tracking_section(..., title=False)`. **clips:** `show_evidence(..., title=False)`.
  - **charts:** appearances per video full width; by Unit ID and by recording date in two columns. Histogram block removed.
  - **videos:** today's table + Export + link to Results.
- [ ] **Step 2: i18n** (en / lo): `dash.tab.overview` "Overview" / "ພາບລວມ", `dash.tab.map` "Tracking map" / "ແຜນທີ່ຕິດຕາມ", `dash.tab.clips` "Matching clips" / "ຄລິບທີ່ພົບ", `dash.tab.charts` "Charts" / "ແຜນພູມ", `dash.tab.videos` "All videos" / "ວິດີໂອທັງໝົດ", `dash.head_meta {when} {v} {n}`, `dash.where_found`.
- [ ] **Step 3: Run** `.venv/Scripts/python.exe -m pytest -q` and `py_compile pages/dashboard.py ui/tracking.py` — Expected: all PASS

---

### Task 4: Browser check on the scratchpad copy

- [ ] Sync code to the scratchpad copy, start it on port 8610, script with Playwright (global Python):
  1. Results and Dashboard in English and Lao: open every tab, assert no `[data-testid="stException"]`, screenshot each tab; review the screenshots for clutter/alignment.
  2. Results › Review matches: select a row → detail with matched reference photo; still on that tab.
  3. Open Dashboard › Charts, switch language → Charts still open.
  4. Dashboard: untick the only Unit ID → warning, no exception.
  5. Empty state: on a second copy with `data/results` emptied → both pages show their empty message.
- [ ] Stop the server.

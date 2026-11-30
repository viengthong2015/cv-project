# Results and Dashboard in tabs — design (short)

Date: 2026-11-30 · Size: small change (short design) · Approved by the user in chat ("yes").

## Intent
Results and Dashboard feel cluttered and mixed up: Dashboard is one ~4,900 px page (cards, findings, map,
timeline, clips, 3 charts, histogram, table), Results mixes settings, per-video summary, histogram, table,
appearances and "Delete all data". Split each page into a short header + tabs, one topic per tab, so the
information is easy to find and understand. "Each session" was read as "each section" (stated to the user).

## Approaches
- **Tabs with lazy content (chosen, my call):** `st.tabs(..., key=..., on_change="rerun")`; only the open tab's
  content runs (`tab.open`). Works on Streamlit 1.57 and 1.67. Fast, and the Leaflet map never renders in a
  hidden tab (a hidden iframe gets size 0 and draws wrongly).
- Plain `st.tabs` (all tabs computed every run): slower, map-in-hidden-tab problem. Rejected.
- Segmented control as a tab bar: works, but looks like buttons, not tabs. Rejected.

## Design
**Shared:** a helper that draws translated tabs, remembers the open tab per page across reruns, page
switches and language changes, and tells the page which tab is open. Tab bar styled to the app theme
(ink text, indigo underline on the open tab, icons); no other new decoration.

**Dashboard** — header (always visible): searched person with all reference photos used, when, number of
videos, "New search"; filters (Unit ID, date) + thresholds note. Tabs:
1. Overview — the 6 number cards, key findings in a panel, short "where the person was found" list per video.
2. Tracking map — map, sighting panel, timeline (as today).
3. Evidence clips — best matches + selected frame and clip (as today).
4. Charts — appearances per video (full width), by Unit ID + by recording date side by side.
5. All videos — full table, Export CSV, link to Results.
The histogram is removed from Dashboard (it lives in Results › Matching settings).

**Results** — header: thresholds and the live counts ("Accepted ≥ 36% · Possible ≥ 28% → 1 accepted ·
4 to review") and which search the results belong to. Tabs:
1. Review matches — filters, table, selected match (frame, clip, matched reference photo, review buttons);
   closest faces when nothing matched.
2. Matching settings — presets + sliders, histogram with the threshold lines, explanation.
3. Appearances — per-video table + chart, appearances grouped in time.
4. Export & data — Export CSV, Delete all data.

**Text:** new tab names and header lines in en.json and lo.json (user reviews the Lao; results = ຜົນຮັບ).

## Non-goals
No search history (only the last search is kept, as today). No new charts or numbers. Look stays the app's
navy/gold theme. No change to the Person Search page.

## Left to the builder
Icons, exact spacing, wording of the header lines, how the overview list looks.

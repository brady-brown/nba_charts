"""
zones.py — THE shot-zone classifier. One copy, imported by everything.

Hog Charts ended up with classify_shot_zones triplicated across build_site.py,
scout_lib.py and build_shot_diet.py (ARCHITECTURE_REVIEW G4). This is the single
Python source of truth.

⚠️ site/js/zone-chart.js mirrors this geometry client-side (it must — the SVG
wedges are drawn in the browser). If you change a boundary here, change it there
too, or the coloured wedge will stop matching the number inside it.

COORDINATES (nba_api shotchartdetail)
-------------------------------------
    LOC_X : lateral, tenths of a foot, hoop at 0, positive = the SHOOTER's
            right as they face the basket (nba.com labels x>0 "Right Side(R)";
            Kawhi's 2019 G7 right-baseline winner is x=+149). The site draws
            the hoop at the bottom, so its renderers negate x to compensate.
    LOC_Y : toward halfcourt, tenths of a foot, hoop at 0 (slightly negative
            behind the baseline)

14-wedge "2K-style" scheme: a restricted-area disk, then concentric rings
(close mid / mid / three) sliced into angular wedges. NBA geometry — the 3PT arc
is 23.75 ft with 22 ft corners, NOT the college 22.146/21.65.

    rings   RA < 4ft · close 4-11ft · mid 11ft-arc · three beyond arc
    angle   0deg = right baseline, 90deg = straight out, 180deg = left baseline
"""

from __future__ import annotations

import numpy as np

# Court constants, in tenths of a foot to match LOC_X / LOC_Y directly.
RA_R      = 40.0     # restricted area radius (4 ft)
CLOSE_R   = 110.0    # close-mid outer radius (11 ft)
THREE_R   = 237.5    # NBA 3PT arc (23.75 ft)
CORNER_X  = 220.0    # NBA corner 3 straight (22 ft)
Y_MEET    = float(np.sqrt(THREE_R**2 - CORNER_X**2))   # ~89.5 — corner/arc junction
HEAVE_R   = 400.0    # 40 ft+ — excluded as heaves

ZONE_NAMES = [
    "Restricted Area",                                              # 0
    "Close Mid - Right", "Close Mid - Center", "Close Mid - Left",  # 1-3
    "Mid - Right", "Mid - Right Center", "Mid - Center",            # 4-6
    "Mid - Left Center", "Mid - Left",                              # 7-8
    "3PT - Right", "3PT - Right Center", "3PT - Center",            # 9-11
    "3PT - Left Center", "3PT - Left",                              # 12-13
]
ZONE_INDEX = {name: i for i, name in enumerate(ZONE_NAMES)}
THREE_POINT_ZONES = {"3PT - Right", "3PT - Right Center", "3PT - Center",
                     "3PT - Left Center", "3PT - Left"}


def classify(loc_x, loc_y) -> np.ndarray:
    """Vectorised: arrays of LOC_X/LOC_Y -> array of zone-name strings.

    Shots that are heaves or otherwise unclassifiable come back as "Heave" /
    "Unknown" so callers can drop them explicitly rather than silently binning
    a 60-footer into the mid-range.
    """
    x = np.asarray(loc_x, dtype=float)
    y = np.asarray(loc_y, dtype=float)

    dist = np.sqrt(x**2 + y**2)
    angle = np.degrees(np.arctan2(y, x))
    # Behind-the-baseline shots come back negative; unwrap so the left corner
    # stays near 180 instead of jumping to -180.
    angle = np.where(angle < -90, angle + 360, angle)

    is_heave = dist >= HEAVE_R
    is_rim   = ~is_heave & (dist < RA_R)
    is_three = ~is_heave & ~is_rim & (
        (dist >= THREE_R) | ((np.abs(x) >= CORNER_X) & (y <= Y_MEET))
    )
    is_close = ~is_heave & ~is_rim & ~is_three & (dist < CLOSE_R)
    is_mid   = ~is_heave & ~is_rim & ~is_three & ~is_close

    out = np.full(x.shape, "Unknown", dtype=object)
    out[is_heave] = "Heave"
    out[is_rim]   = "Restricted Area"

    out[is_close & (angle < 60)]                    = "Close Mid - Right"
    out[is_close & (angle >= 60) & (angle < 120)]   = "Close Mid - Center"
    out[is_close & (angle >= 120)]                  = "Close Mid - Left"

    out[is_mid & (angle < 36)]                      = "Mid - Right"
    out[is_mid & (angle >= 36)  & (angle < 72)]     = "Mid - Right Center"
    out[is_mid & (angle >= 72)  & (angle < 108)]    = "Mid - Center"
    out[is_mid & (angle >= 108) & (angle < 144)]    = "Mid - Left Center"
    out[is_mid & (angle >= 144)]                    = "Mid - Left"

    out[is_three & (angle < 36)]                    = "3PT - Right"
    out[is_three & (angle >= 36)  & (angle < 72)]   = "3PT - Right Center"
    out[is_three & (angle >= 72)  & (angle < 108)]  = "3PT - Center"
    out[is_three & (angle >= 108) & (angle < 144)]  = "3PT - Left Center"
    out[is_three & (angle >= 144)]                  = "3PT - Left"
    return out


def zone_records(made, zones) -> list[list[int]]:
    """[[zone_index, makes, attempts], ...] — compact form for the browser
    (zone names live once in ZONE_NAMES, not repeated per row)."""
    made = np.asarray(made, dtype=float)
    zones = np.asarray(zones, dtype=object)
    out = []
    for name, idx in ZONE_INDEX.items():
        m = zones == name
        att = int(m.sum())
        if att:
            out.append([idx, int(made[m].sum()), att])
    return out


def baselines(made, zones) -> list[float | None]:
    """League-average FG% per zone index — drives the relative-to-average colours."""
    made = np.asarray(made, dtype=float)
    zones = np.asarray(zones, dtype=object)
    out = []
    for name in ZONE_NAMES:
        m = zones == name
        att = int(m.sum())
        out.append(round(float(made[m].sum()) / att, 4) if att else None)
    return out

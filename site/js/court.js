/* ════════════════════════════════════════════════════════════════════════
   court.js — NBA half-court geometry + the shot-density renderer.

   Hog Charts ended up with this duplicated in three places (shot-charts.html,
   net-ratings.html, player-card.js) and the review flags it (C2). One copy.

   Geometry is in FEET with the hoop at the origin, matching nba_api's
   LOC_X/LOC_Y (which are tenths of a foot, hoop-centred). It MUST agree with
   pipeline/zones.py: 23.75ft arc, 22ft corners.

   API:
     Court.traces(lineColor)                  → Plotly line traces for the court
     Court.layout()                           → Plotly layout for a half-court
     Court.renderDensity(el, xs, ys)          → draw the density heatmap (lazy Plotly)
     Court.xyFor(shots, playerIdx)            → pull one player's coords out of the
                                                flat [game,x,y,made,player] array
     Court.sentinelShare(xs, ys)              → fraction of shots with no recorded
                                                coordinate (see NO-COORDINATE below)
   ════════════════════════════════════════════════════════════════════════ */
const Court = (function () {
  "use strict";

  const BASE = -5.25;          // baseline, relative to the hoop
  const CORNER = 22, R3 = 23.75;

  function arcPts(cx, cy, r, t0, t1, n = 80) {
    const x = [], y = [];
    for (let i = 0; i < n; i++) {
      const t = (t0 + (t1 - t0) * i / (n - 1)) * Math.PI / 180;
      x.push(cx + r * Math.cos(t)); y.push(cy + r * Math.sin(t));
    }
    return { x, y };
  }

  function traces(lc = "rgba(15,23,42,0.35)") {
    const S = [], ln = (x0, y0, x1, y1) => S.push({ x: [x0, x1], y: [y0, y1] });
    ln(-25, BASE, 25, BASE); ln(-25, BASE, -25, 32); ln(25, BASE, 25, 32);
    ln(-3, -4.25, 3, -4.25);                 // backboard
    S.push(arcPts(0, 0, 0.75, 0, 360));      // rim
    S.push(arcPts(0, 0, 4, 0, 180));         // restricted area
    ln(-8, BASE, -8, 13.75); ln(8, BASE, 8, 13.75); ln(-8, 13.75, 8, 13.75);  // paint
    S.push(arcPts(0, 13.75, 6, 0, 180));     // free-throw circle
    const junc = Math.sqrt(R3 * R3 - CORNER * CORNER);
    const ang = Math.atan2(junc, CORNER) * 180 / Math.PI;
    ln(-CORNER, BASE, -CORNER, junc); ln(CORNER, BASE, CORNER, junc);
    S.push(arcPts(0, 0, R3, ang, 180 - ang));
    return S.map(s => ({ type: "scatter", x: s.x, y: s.y, mode: "lines",
                         line: { color: lc, width: 1.4 }, hoverinfo: "skip", showlegend: false }));
  }

  function layout(height = 360) {
    return {
      paper_bgcolor: "#FFFFFF", plot_bgcolor: "#FFFFFF",
      height, margin: { l: 6, r: 6, t: 6, b: 6 },
      showlegend: false, dragmode: false,
      xaxis: { range: [-26, 26], visible: false, scaleanchor: "y", scaleratio: 1, constrain: "domain" },
      yaxis: { range: [-6, 32], visible: false, constrain: "domain" },
    };
  }

  /** Pull one player's shot coords out of the flat [game,x,y,made,player] array.
      playerIdx < 0 means "everyone". */
  function xyFor(shots, playerIdx = -1) {
    const xs = [], ys = [];
    for (let i = 0; i < shots.length; i += 5) {
      if (playerIdx >= 0 && shots[i + 4] !== playerIdx) continue;
      xs.push(shots[i + 1] / 10); ys.push(shots[i + 2] / 10);
    }
    return { xs, ys };
  }

  /* ── NO-COORDINATE SHOTS, and why the scale is clipped ──────────────────
     Before 2010-11, stats.nba.com recorded every rim attempt (dunk, layup,
     tip-in) with SHOT_DISTANCE 0 and LOC_X/LOC_Y of exactly (0,0) — it knew
     the shot was at the rim but never captured where. That is 25% of a
     typical 2000s season and 36% of 1996-97, all piled on one point.

     The damage is to the colour ramp, not the data. Plotly scales z linearly
     from 0 to the largest bin; in 1996-97 that bin holds 52% of the team's
     shots and is 56x the next one, so every other bin lands in the bottom 2%
     of the ramp and the court reads as a single dot at the rim. Anchoring the
     ramp to a high percentile of the *occupied* bins instead keeps the rim
     saturated — it genuinely is the hottest spot — while giving the paint,
     mid-range and arc a real gradient. Modern seasons gain from this too:
     2024-25's top bin is only 5% of shots, but the ramp was still pinned to it.

     We do not invent coordinates for the (0,0) shots. Callers that want to
     caveat an old season can ask sentinelShare() how many there were. */
  const XBINS = { start: -25, end: 25, size: 2 };
  const YBINS = { start: -5, end: 32, size: 2 };
  const CLIP = 0.98;           // percentile of occupied bins that saturates

  /** Count into the same grid Plotly will use, then take the CLIP percentile.
      Approximate by design — this only picks a colour ceiling. */
  function densityCeiling(xs, ys) {
    const nx = Math.ceil((XBINS.end - XBINS.start) / XBINS.size);
    const ny = Math.ceil((YBINS.end - YBINS.start) / YBINS.size);
    const counts = new Int32Array(nx * ny);
    for (let i = 0; i < xs.length; i++) {
      const ix = Math.floor((xs[i] - XBINS.start) / XBINS.size);
      const iy = Math.floor((ys[i] - YBINS.start) / YBINS.size);
      if (ix >= 0 && ix < nx && iy >= 0 && iy < ny) counts[iy * nx + ix]++;
    }
    const occupied = Array.from(counts).filter(c => c > 0).sort((a, b) => a - b);
    if (!occupied.length) return 1;
    return Math.max(1, occupied[Math.min(occupied.length - 1,
                                         Math.floor(occupied.length * CLIP))]);
  }

  /** Fraction of shots sitting on the (0,0) "no coordinate captured" sentinel. */
  function sentinelShare(xs, ys) {
    if (!xs.length) return 0;
    let n = 0;
    for (let i = 0; i < xs.length; i++) if (xs[i] === 0 && ys[i] === 0) n++;
    return n / xs.length;
  }

  /** Density heatmap. Plotly is lazy-loaded (4.6MB) — only on first render. */
  async function renderDensity(el, xs, ys, height = 360) {
    if (!xs.length) { el.innerHTML = ""; return false; }
    let Plotly;
    try { Plotly = await ensurePlotly(); } catch { return false; }
    // +LOC_X is the SHOOTER's right (nba.com tags x>0 "Right Side"), but the
    // hoop is drawn at the bottom, where the shooter's right is screen-left.
    // Mirror here, at draw time only; xyFor keeps returning nba.com's coords.
    // The court lines are symmetric, so they need no flip.
    xs = xs.map(x => -x);
    const zmax = densityCeiling(xs, ys);
    Plotly.react(el, [
      // Plotly's built-in YlOrRd runs dark-red -> pale-yellow as z goes 0 -> 1,
      // the reverse of the usual heat-map reading. Without reversescale the empty
      // floor renders as the hottest colour and the rim as the coldest.
      { type: "histogram2dcontour", x: xs, y: ys, colorscale: "YlOrRd", reversescale: true,
        showscale: false, hoverinfo: "skip",
        // Explicit contour levels rather than ncontours: the bands have to line up
        // with the clipped ceiling, and anything above it folds into the top band.
        contours: { coloring: "fill", showlines: false,
                    start: 0, end: zmax, size: zmax / 18 },
        xbins: XBINS, ybins: YBINS, zauto: false, zmin: 0, zmax },
      ...traces("rgba(15,23,42,0.35)"),
    ], layout(height), { displaylogo: false, staticPlot: true });
    return true;
  }

  return { traces, layout, renderDensity, xyFor, arcPts, sentinelShare };
})();

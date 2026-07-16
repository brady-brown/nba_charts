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

  /** Density heatmap. Plotly is lazy-loaded (4.6MB) — only on first render. */
  async function renderDensity(el, xs, ys, height = 360) {
    if (!xs.length) { el.innerHTML = ""; return false; }
    let Plotly;
    try { Plotly = await ensurePlotly(); } catch { return false; }
    Plotly.react(el, [
      // Plotly's built-in YlOrRd runs dark-red -> pale-yellow as z goes 0 -> 1,
      // the reverse of the usual heat-map reading. Without reversescale the empty
      // floor renders as the hottest colour and the rim as the coldest.
      { type: "histogram2dcontour", x: xs, y: ys, colorscale: "YlOrRd", reversescale: true,
        showscale: false, ncontours: 18, hoverinfo: "skip",
        contours: { coloring: "fill", showlines: false },
        xbins: { start: -25, end: 25, size: 2 }, ybins: { start: -5, end: 32, size: 2 }, zmin: 0 },
      ...traces("rgba(15,23,42,0.35)"),
    ], layout(height), { displaylogo: false, staticPlot: true });
    return true;
  }

  return { traces, layout, renderDensity, xyFor, arcPts };
})();

/* ════════════════════════════════════════════════════════════════════════
   percentile.js — shared percentile machinery for every table on the site.

   Ranks a row's stat against the FULL qualified pool for the current scope, NOT
   the filtered view. That matters: if you filter to guards, a guard's TS%
   percentile shouldn't jump — it still means "vs everyone who qualifies". Same
   convention Cleaning the Glass uses.

   The pool definition (who qualifies, which keys) is page-specific and stays on
   the page. This module owns the reusable parts:

     Percentile.buildPools(rows, keys, qualifies) → { key: ascending values }
     Percentile.rank(pool, val, higherBetter)     → 0–100 (100 = best) or null
     Percentile.playerQualifier(rows)             → row => bool, THE player-pool gate
     Percentile.color(p)                          → { bg, fg }
     Percentile.label(p)                          → "94th"

   Colour is tuned for the LIGHT theme: the tint fades to nothing at the median
   and only deepens toward the extremes, so a full table doesn't turn into a
   traffic light. (Hog Charts' version returns dark-theme values — don't copy
   those in.)
   ════════════════════════════════════════════════════════════════════════ */
const Percentile = (function () {
  "use strict";

  // first index i with arr[i] >= x  (count of values strictly < x)
  function lowerBound(arr, x) {
    let lo = 0, hi = arr.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (arr[m] < x) lo = m + 1; else hi = m; }
    return lo;
  }
  // first index i with arr[i] > x
  function upperBound(arr, x) {
    let lo = 0, hi = arr.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (arr[m] <= x) lo = m + 1; else hi = m; }
    return lo;
  }

  /** Ascending value array per key, from rows passing qualifies(row). */
  function buildPools(rows, keys, qualifies) {
    const q = qualifies || (() => true);
    const out = {};
    keys.forEach(k => {
      const vals = [];
      for (const r of (rows || [])) {
        if (!q(r)) continue;
        const x = r[k];
        if (x != null && !isNaN(x)) vals.push(+x);
      }
      vals.sort((a, b) => a - b);
      out[k] = vals;
    });
    return out;
  }

  /** 0–100 where 100 = best. higherBetter=false flips it for stats where low
      is good (turnovers, defensive rating, opponent shooting). */
  function rank(arr, val, higherBetter = true) {
    if (!arr || arr.length < 2 || val == null || isNaN(val)) return null;
    const n = arr.length;
    const below = lowerBound(arr, val);
    const above = n - upperBound(arr, val);
    // (n - 1) makes a pool member span exactly 0–100. A value from OUTSIDE the
    // pool (a non-qualifier, still badged) can beat every member: below = n,
    // giving 100·n/(n-1) — "107th" with a 16-player pool. Clamp it to the ends.
    const p = 100 * (higherBetter ? below : above) / (n - 1);
    return Math.min(100, Math.max(0, p));
  }

  /* Who counts in a player percentile pool. Shared by Player Stats and the
     player card so a badge can't disagree with the row you clicked.
     15 GP / 12 MPG is "a real sample, not a 3-game cameo" — but a flat 15 GP
     empties the pool early in a season (Nov 17 2026: teams at 12–15 GP, 16 of
     349 players qualified), and short playoff runs never reach it. So the GP bar
     is half the most games anyone in the scope has played, capped at 15. */
  const PCT_MIN_GP = 15, PCT_MIN_MPG = 12, PCT_GP_FRAC = 0.5;
  function playerQualifier(rows) {
    let maxGp = 0;
    for (const r of (rows || [])) maxGp = Math.max(maxGp, r.gp ?? 0);
    const minGp = Math.min(PCT_MIN_GP, Math.ceil(PCT_GP_FRAC * maxGp));
    return r => (r.gp ?? 0) >= minGp && (r.mpg ?? 0) >= PCT_MIN_MPG;
  }

  /** Diverging tint: red (0) → transparent (50) → green (100).
      Alpha scales with distance from the median so mid values stay clean. */
  function color(p) {
    if (p == null) return { bg: "transparent", fg: "inherit" };
    const hue = (p / 100) * 130;                 // 0 = red, 130 = green
    const a = Math.abs(p - 50) / 50 * 0.30;      // 0 at median → .30 at extremes
    return {
      bg: `hsla(${hue.toFixed(0)},68%,45%,${a.toFixed(3)})`,
      fg: Math.abs(p - 50) > 34 ? `hsl(${hue.toFixed(0)},85%,24%)` : "inherit",
    };
  }

  const SUF = p => {
    const n = Math.round(p);
    if (n % 100 >= 11 && n % 100 <= 13) return "th";
    return ({ 1: "st", 2: "nd", 3: "rd" })[n % 10] || "th";
  };
  /** "94th" — for the percentile display mode and the player card. */
  function label(p) {
    if (p == null) return "—";
    const n = Math.round(p);
    return `${n}${SUF(n)}`;
  }

  return { buildPools, rank, color, label, playerQualifier };
})();

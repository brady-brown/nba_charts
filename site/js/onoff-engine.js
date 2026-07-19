/* ════════════════════════════════════════════════════════════════════════
   onoff-engine.js — compute ANY on/off split in the browser.

   Consumes the per-team payload from pipeline/onoff.py:
     roster : [{id, n}]
     stints : flat ints, 10 per stint —
              [p0..p4, pts_for, poss_for*10, pts_ag, poss_ag*10, secs]
     shots  : flat ints, 4 per shot — [stint_idx, zone_idx, made, off]
              off=1 we shot it, off=0 the OPPONENT shot it (our D was on).

   Everything is precomputed nowhere: pick any set of players and get their
   on/off plus the opponent's shot profile by zone, with no possession
   threshold. Possessions come back divided by 10 (they're stored ×10 because
   0.44*FTA makes them fractional).

   The stints are already garbage-time filtered by the pipeline, so a 1-man
   split here equals that player's on/off on every other page.
   ════════════════════════════════════════════════════════════════════════ */
const OnOff = (function () {
  "use strict";

  const STRIDE = 10, SHOT_STRIDE = 4;

  /** Bitmask per stint for fast membership tests (rosters are < 32 players
      per scope in practice; fall back to a Set scan beyond that). */
  function index(payload) {
    const n = payload.stints.length / STRIDE;
    const masks = new Uint32Array(n);
    const wide = payload.roster.length > 31 ? [] : null;
    for (let s = 0; s < n; s++) {
      const o = s * STRIDE;
      let m = 0;
      const set = wide ? new Set() : null;
      for (let k = 0; k < 5; k++) {
        const pi = payload.stints[o + k];
        if (wide) set.add(pi); else m |= (1 << pi);
      }
      if (wide) wide.push(set); else masks[s] = m;
    }
    return { n, masks, wide, payload };
  }

  const _has = (ix, s, pi) => ix.wide ? ix.wide[s].has(pi) : !!(ix.masks[s] & (1 << pi));

  /** Which stints have ALL of `idxs` on (mode "all") / NONE of them (mode "none"). */
  function selectStints(ix, idxs, mode) {
    const out = [];
    for (let s = 0; s < ix.n; s++) {
      let hits = 0;
      for (const pi of idxs) if (_has(ix, s, pi)) hits++;
      if (mode === "all" ? hits === idxs.length : hits === 0) out.push(s);
    }
    return out;
  }

  /** Stints where every player in `onIdxs` is ON the floor AND every player in
      `offIdxs` is OFF it — the two-bucket Lineup Builder filter. */
  function selectFilter(ix, onIdxs, offIdxs) {
    const out = [];
    for (let s = 0; s < ix.n; s++) {
      let ok = true;
      for (const pi of onIdxs) if (!_has(ix, s, pi)) { ok = false; break; }
      if (ok) for (const pi of offIdxs) if (_has(ix, s, pi)) { ok = false; break; }
      if (ok) out.push(s);
    }
    return out;
  }

  /** Aggregate ratings over a stint selection. */
  function agg(ix, sel) {
    const S = ix.payload.stints;
    let pf = 0, pof = 0, pa = 0, poa = 0, secs = 0;
    for (const s of sel) {
      const o = s * STRIDE;
      pf += S[o + 5]; pof += S[o + 6]; pa += S[o + 7]; poa += S[o + 8]; secs += S[o + 9];
    }
    pof /= 10; poa /= 10;
    const mins = secs / 60;
    if (pof <= 0 || poa <= 0) return null;
    const ortg = pf / pof * 100, drtg = pa / poa * 100;
    return {
      ortg, drtg, net: ortg - drtg,
      poss: pof + poa, mins,
      pace: mins > 0 ? ((pof + poa) / 2) / mins * 48 : null,
      stints: sel.length,
    };
  }

  /** Opponent (or own) shot profile by zone over a stint selection.
      side: "opp" = shots the opponent took while our selection was on;
            "own" = shots we took.
      Returns [{z, made, att, pct}] for zones with attempts. */
  function zoneProfile(ix, sel, side) {
    const want = side === "own" ? 1 : 0;
    const inSel = new Uint8Array(ix.n);
    for (const s of sel) inSel[s] = 1;
    const made = new Array(14).fill(0), att = new Array(14).fill(0);
    const H = ix.payload.shots;
    for (let i = 0; i < H.length; i += SHOT_STRIDE) {
      if (H[i + 3] !== want) continue;
      if (!inSel[H[i]]) continue;
      const z = H[i + 1];
      att[z]++; if (H[i + 2]) made[z]++;
    }
    const out = [];
    for (let z = 0; z < 14; z++) if (att[z] > 0) out.push({ z, made: made[z], att: att[z], pct: made[z] / att[z] });
    return out;
  }

  /** The headline call: on/off for a set of roster indices, plus both teams'
      shot profiles in each split. */
  function split(ix, idxs, side = "opp") {
    const on = selectStints(ix, idxs, "all");
    const off = selectStints(ix, idxs, "none");
    const onA = agg(ix, on), offA = agg(ix, off);
    return {
      on: onA, off: offA,
      diff: onA && offA ? onA.net - offA.net : null,
      onZones: zoneProfile(ix, on, side),
      offZones: zoneProfile(ix, off, side),
    };
  }

  /** Zone totals collapsed into readable buckets for a compact w/wo table. */
  const BUCKETS = [
    ["Rim", [0]],
    ["Close mid", [1, 2, 3]],
    ["Mid", [4, 5, 6, 7, 8]],
    ["Corner 3", [9, 13]],
    ["Above break 3", [10, 11, 12]],
  ];
  function buckets(zones) {
    const byZ = Object.fromEntries(zones.map(z => [z.z, z]));
    return BUCKETS.map(([label, zs]) => {
      let made = 0, att = 0;
      zs.forEach(z => { const v = byZ[z]; if (v) { made += v.made; att += v.att; } });
      return { label, made, att, pct: att ? made / att : null };
    });
  }

  /** The two-bucket call: ratings + shot profile for one filtered condition
      (all of `onIdxs` on, all of `offIdxs` off). Returns null-safe `split`. */
  function filter(ix, onIdxs, offIdxs, side = "opp") {
    const sel = selectFilter(ix, onIdxs, offIdxs);
    return { split: agg(ix, sel), zones: zoneProfile(ix, sel, side), stints: sel.length };
  }

  return { index, split, filter, selectStints, selectFilter, agg, zoneProfile, buckets, BUCKETS };
})();

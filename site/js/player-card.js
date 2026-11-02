/* ════════════════════════════════════════════════════════════════════════
   player-card.js — THE player modal. Every page uses this one.

   Previously Player Stats and Lineups each had their own modal with different
   content and different markup. One copy, one look, everywhere.

   Content is deliberately bio + quick stats + shot charts. On/off and RAPM are
   NOT here: when you click a face you want to know who he is and how he scores,
   not re-read the impact table you're already looking at.

   Injects its own DOM + CSS on first use, so a page only needs:
       <script src="js/common.js"></script>
       <script src="js/zone-chart.js"></script>
       <script src="js/court.js"></script>
       <script src="js/player-card.js"></script>
       PlayerCard.open(playerId, { season, scope });

   Requires: common.js (loadJSON/ensurePlotly/slugify),
             zone-chart.js (zone SVG), court.js (density).
   ════════════════════════════════════════════════════════════════════════ */
const PlayerCard = (function () {
  "use strict";

  const PS = {};        // `${season}|${scope}` -> {id: row}
  const SHOTS = {};     // `${season}|${scope}|${slug}` -> payload
  let BASE = null;      // zone baselines from shots-index.json, per season|scope
  const IDX = {};
  let built = false;

  const CSS = `
  .pcx-overlay { display:none; position:fixed; inset:0; z-index:300;
    background:rgba(15,23,42,.45); backdrop-filter:blur(3px);
    align-items:center; justify-content:center; }
  .pcx-overlay.open { display:flex; }
  .pcx { background:var(--card); border:1px solid var(--line); border-radius:16px;
    width:min(760px,96vw); max-height:92vh; overflow-y:auto; position:relative;
    box-shadow:0 24px 60px rgba(15,23,42,.22); }
  .pcx-close { position:absolute; top:12px; right:14px; background:var(--card2);
    border:1px solid var(--line); border-radius:50%; width:30px; height:30px;
    font-size:1rem; line-height:28px; text-align:center; cursor:pointer;
    color:var(--muted); z-index:10; }
  .pcx-close:hover { color:var(--t1); border-color:var(--t1); }
  .pcx-head { display:flex; gap:18px; align-items:center; padding:22px 24px 18px;
    border-bottom:1px solid var(--line); }
  .pcx-nm { font-size:1.25rem; font-weight:700; line-height:1.2; }
  .pcx-tm { display:flex; align-items:center; gap:7px; font-size:.85rem;
    color:var(--muted); margin:3px 0 8px; }
  .pcx-chips { display:flex; gap:6px; flex-wrap:wrap; }
  .pcx-chip { font-size:.7rem; font-weight:600; padding:2px 9px; border-radius:20px;
    background:var(--card2); color:var(--muted); }
  .pcx-chip.hl { background:rgba(79,70,229,.10); color:var(--t1); }
  .pcx-bio { display:flex; border-bottom:1px solid var(--line); }
  .pcx-bio div { flex:1; text-align:center; padding:11px 8px; border-right:1px solid var(--line); }
  .pcx-bio div:last-child { border-right:none; }
  .pcx-bv { font-size:1rem; font-weight:700; }
  .pcx-bl { font-size:.68rem; color:var(--muted); text-transform:uppercase;
    letter-spacing:.05em; margin-top:2px; }
  .pcx-stats { display:grid; grid-template-columns:1fr 1fr; padding:16px 24px 8px; gap:0; }
  .pcx-col:first-child { padding-right:18px; border-right:1px solid var(--line); }
  .pcx-col:last-child { padding-left:18px; }
  .pcx-h { font-size:.66rem; font-weight:700; text-transform:uppercase;
    letter-spacing:.06em; color:var(--muted); margin-bottom:5px; }
  .pcx-r { display:flex; justify-content:space-between; padding:3px 0;
    border-bottom:1px solid var(--line2); }
  .pcx-r:last-child { border-bottom:none; }
  .pcx-k { font-size:.78rem; color:var(--muted); }
  .pcx-v { font-size:.86rem; font-weight:600; font-variant-numeric:tabular-nums;
    display:flex; align-items:center; gap:8px; }
  .pcx-pct { font-size:.66rem; font-weight:700; padding:1px 6px; border-radius:20px;
    min-width:34px; text-align:center; color:var(--muted); }
  .pcx-charts { padding:8px 24px 22px; }
  .pcx-cg { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
  @media (max-width:700px){ .pcx-cg, .pcx-stats { grid-template-columns:1fr; }
    .pcx-col:first-child { padding-right:0; border-right:none; padding-bottom:10px; }
    .pcx-col:last-child { padding-left:0; } }
  .pcx-cc { border:1px solid var(--line); border-radius:10px; padding:10px 12px; background:var(--card); }
  .pcx-ct { font-size:.68rem; font-weight:700; text-transform:uppercase;
    letter-spacing:.06em; color:var(--muted); margin-bottom:6px; }
  .pcx-note { color:var(--dim); font-size:.78rem; padding:10px 0; }
  `;

  function build() {
    if (built) return;
    const st = document.createElement("style"); st.textContent = CSS;
    document.head.appendChild(st);
    const el = document.createElement("div");
    el.className = "pcx-overlay"; el.id = "pcx-overlay";
    el.innerHTML = `<div class="pcx">
      <div class="pcx-close" id="pcx-close">✕</div>
      <div class="pcx-head">
        <div style="flex:1;min-width:0">
          <div class="pcx-nm" id="pcx-nm"></div>
          <div class="pcx-tm"><span id="pcx-tm"></span></div>
          <div class="pcx-chips" id="pcx-chips"></div>
        </div>
      </div>
      <div class="pcx-bio" id="pcx-bio"></div>
      <div class="pcx-stats">
        <div class="pcx-col"><div class="pcx-h">Box score</div><div id="pcx-box"></div></div>
        <div class="pcx-col"><div class="pcx-h">Shooting &amp; advanced</div><div id="pcx-adv"></div></div>
      </div>
      <div class="pcx-charts">
        <div id="pcx-note" class="pcx-note"></div>
        <div class="pcx-cg" id="pcx-cg" style="display:none">
          <div class="pcx-cc"><div class="pcx-ct" id="pcx-zt">Zone efficiency</div><div id="pcx-zone"></div></div>
          <div class="pcx-cc"><div class="pcx-ct">Shot density</div><div id="pcx-dens"></div>
            <div id="pcx-dens-note" class="pcx-note"></div></div>
        </div>
      </div></div>`;
    document.body.appendChild(el);
    el.addEventListener("click", e => { if (e.target === el) close(); });
    document.getElementById("pcx-close").addEventListener("click", close);
    document.addEventListener("keydown", e => { if (e.key === "Escape") close(); });
    built = true;
  }

  function close() {
    const el = document.getElementById("pcx-overlay");
    if (el) el.classList.remove("open");
    document.body.style.overflow = "";
    const d = document.getElementById("pcx-dens");
    if (d && window.Plotly) Plotly.purge(d);
    const z = document.getElementById("pcx-zone");
    if (z) z.innerHTML = "";
  }

  const n1 = v => v == null ? "—" : Number(v).toFixed(1);
  const pc = v => v == null ? "—" : (v * 100).toFixed(1) + "%";

  // ── Percentiles ─────────────────────────────────────────────────────────
  // Same pool rules as the Player Stats table so the card can't disagree with
  // the row you clicked: full scope, qualified players only.
  const LOWER_BETTER = new Set(["tpg", "tovp", "drtg"]);
  const PCT_MIN_GP = 15, PCT_MIN_MPG = 12;
  const POOLS = {};
  function pools(season, scope, rows) {
    const key = `${season}|${scope}`;
    if (!POOLS[key] && typeof Percentile !== "undefined") {
      const keys = ["ppg","rpg","apg","spg","bpg","tpg","fgapg","fg3a",
                    "ts","efg","fg","fg3","ft","usg","trbp","astp","stlp","blkp"];
      POOLS[key] = Percentile.buildPools(rows, keys,
        r => (r.gp ?? 0) >= PCT_MIN_GP && (r.mpg ?? 0) >= PCT_MIN_MPG);
    }
    return POOLS[key] || {};
  }
  let _pool = {};
  function badge(key, val) {
    if (typeof Percentile === "undefined" || !_pool[key]) return "";
    const p = Percentile.rank(_pool[key], val, !LOWER_BETTER.has(key));
    if (p == null) return "";
    const { bg, fg } = Percentile.color(p);
    return `<span class="pcx-pct" style="background:${bg};color:${fg === "inherit" ? "var(--muted)" : fg}">${Percentile.label(p)}</span>`;
  }

  const row = (k, v, key, raw) =>
    `<div class="pcx-r"><span class="pcx-k">${k}</span>` +
    `<span class="pcx-v">${badge(key, raw)}${v}</span></div>`;

  async function ensurePlayers(season, scope) {
    const key = `${season}|${scope}`;
    if (!PS[key]) {
      const sfx = (typeof scopeSuffix === "function") ? scopeSuffix(scope) : "";
      const d = await loadJSON(`data/${season}/player-stats${sfx}.json`);
      PS[key] = d?.players ? Object.fromEntries(d.players.map(p => [p.id, p])) : {};
    }
    return PS[key];
  }

  async function ensureShots(season, scope, teamName) {
    const slug = slugify(teamName);
    const key = `${season}|${scope}|${slug}`;
    if (!(key in SHOTS)) {
      SHOTS[key] = await loadJSON(`data/${season}/shots/${scope}/${slug}.json`);
    }
    if (!IDX[`${season}|${scope}`]) {
      IDX[`${season}|${scope}`] = await loadJSON(`data/${season}/shots-index.json`);
    }
    return SHOTS[key];
  }

  /** Open the card. playerId is an NBA player id.
      opts: { season, scope='reg', name?, teamName? } — name/teamName are used as
      a fallback header when the player isn't in this scope's stats file. */
  async function open(playerId, opts = {}) {
    build();
    const season = opts.season, scope = opts.scope || "reg";
    const overlay = document.getElementById("pcx-overlay");
    overlay.classList.add("open");
    document.body.style.overflow = "hidden";

    document.getElementById("pcx-nm").textContent = opts.name ?? "…";
    document.getElementById("pcx-tm").textContent = opts.teamName ?? "";
    document.getElementById("pcx-note").textContent = "Loading…";
    document.getElementById("pcx-cg").style.display = "none";
    document.getElementById("pcx-box").innerHTML = "";
    document.getElementById("pcx-adv").innerHTML = "";
    document.getElementById("pcx-bio").innerHTML = "";
    document.getElementById("pcx-chips").innerHTML = "";

    const players = await ensurePlayers(season, scope);
    const p = players[playerId];
    _pool = pools(season, scope, Object.values(players));

    if (!p) {
      // He didn't qualify for this scope's stats (min GP/MPG) — still show who he
      // is, and his shots when the caller knows his team (they have no minimum).
      document.getElementById("pcx-nm").textContent = opts.name ?? playerId;
      const msg = "No qualifying stats for this player in this scope.";
      if (opts.teamName) await renderShots(season, scope, playerId, opts.name, opts.teamName, msg);
      else document.getElementById("pcx-note").textContent = msg;
      return;
    }

    document.getElementById("pcx-nm").textContent = p.n;
    document.getElementById("pcx-tm").textContent = `${p.t}${p.conf ? " · " + p.conf : ""}`;
    document.getElementById("pcx-chips").innerHTML = [
      p.jn ? `<span class="pcx-chip">#${p.jn}</span>` : "",
      p.pos ? `<span class="pcx-chip">${p.pos}</span>` : "",
      p.exp ? `<span class="pcx-chip hl">${p.exp}</span>` : "",
      p.draft ? `<span class="pcx-chip">${p.draft}</span>` : "",
      p.country && p.country !== "USA" ? `<span class="pcx-chip">${p.country}</span>` : "",
    ].join("");
    document.getElementById("pcx-bio").innerHTML = [
      [p.ht ?? "—", "Height"], [p.wt ?? "—", "Weight"],
      [p.age ?? "—", "Age"], [p.gp ?? "—", "Games"], [n1(p.mpg), "MPG"],
    ].map(([v, l]) => `<div><div class="pcx-bv">${v}</div><div class="pcx-bl">${l}</div></div>`).join("");

    document.getElementById("pcx-box").innerHTML =
        row("PPG", n1(p.ppg), "ppg", p.ppg) + row("RPG", n1(p.rpg), "rpg", p.rpg)
      + row("APG", n1(p.apg), "apg", p.apg) + row("SPG", n1(p.spg), "spg", p.spg)
      + row("BPG", n1(p.bpg), "bpg", p.bpg) + row("TOV", n1(p.tpg), "tpg", p.tpg)
      + row("FGA", n1(p.fgapg), "fgapg", p.fgapg) + row("3PA", n1(p.fg3a), "fg3a", p.fg3a);
    document.getElementById("pcx-adv").innerHTML =
        row("TS%", pc(p.ts), "ts", p.ts) + row("eFG%", pc(p.efg), "efg", p.efg)
      + row("FG%", pc(p.fg), "fg", p.fg) + row("3P%", pc(p.fg3), "fg3", p.fg3)
      + row("FT%", pc(p.ft), "ft", p.ft) + row("USG%", n1(p.usg), "usg", p.usg)
      + row("TRB%", n1(p.trbp), "trbp", p.trbp) + row("AST%", n1(p.astp), "astp", p.astp)
      + row("STL%", n1(p.stlp), "stlp", p.stlp) + row("BLK%", n1(p.blkp), "blkp", p.blkp);

    await renderShots(season, scope, playerId, p.n, p.t);
  }

  // ── Shot charts ──────────────────────────────────────────────────────────
  // msg stays in the note above the charts (e.g. why the stat tables are empty).
  async function renderShots(season, scope, playerId, name, teamName, msg = "") {
    const note = document.getElementById("pcx-note");
    const say = s => { note.textContent = [msg, s].filter(Boolean).join(" "); };
    const shots = await ensureShots(season, scope, teamName);
    if (!shots) { say("No shot data for this team/scope."); return; }
    // Match by id first — names drift between feeds (Porziņģis vs Porzingis).
    let pi = (shots.player_ids ?? []).indexOf(Number(playerId));
    if (pi < 0 && name) pi = shots.players.indexOf(name);
    if (pi < 0) { say("No shot attempts for this team/scope."); return; }
    // Precomputed for 30+ FGA players; below that, classify the raw shots here.
    const zi = shots.player_zones?.[shots.players[pi]]
      ?? ZoneChart.computeZones(shots.shots, (_g, q) => q === pi);

    const idx = IDX[`${season}|${scope}`];
    const made = zi.reduce((s, z) => s + z[1], 0), att = zi.reduce((s, z) => s + z[2], 0);
    document.getElementById("pcx-zt").textContent =
      `Zone efficiency — ${made}/${att} FG (${(made / att * 100).toFixed(1)}%)`;
    say("");
    document.getElementById("pcx-dens-note").textContent = "";
    document.getElementById("pcx-cg").style.display = "";

    // rAF so the containers have layout before the charts measure them.
    requestAnimationFrame(async () => {
      try {
        ZoneChart.render(document.getElementById("pcx-zone"), zi, {
          zones: idx?.zones, baselines: idx?.scopes?.[scope]?.baselines, minAtt: 4,
        });
      } catch (e) { console.error("zone chart:", e); }
      const { xs, ys } = Court.xyFor(shots.shots, pi);
      const dens = document.getElementById("pcx-dens");
      const densNote = document.getElementById("pcx-dens-note");
      const ok = await Court.renderDensity(dens, xs, ys, 320);
      if (!ok) {
        dens.innerHTML = `<div class="pcx-note">Density chart unavailable.</div>`;
        return;
      }
      // This era logged rim attempts without a coordinate — they pile onto
      // (0,0). Same caveat the Shot Charts page carries; see court.js.
      const sentinel = Court.sentinelShare(xs, ys);
      densNote.textContent = sentinel >= 0.05
        ? `${(sentinel * 100).toFixed(0)}% of these attempts were recorded at the rim `
          + `with no coordinate, and stack onto one point.`
        : "";
    });
  }

  return { open, close };
})();

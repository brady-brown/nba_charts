// Shared utilities for the NBA charts site (NBA fork of Hog Charts common.js)

// Team/player name → URL slug. MUST stay identical to the Python slugify() in
// pipeline/build_common.py — per-team JSON filenames depend on it.
function slugify(s) {
  return String(s).toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
}

// NBA season keys are native strings ("2025-26") — no transformation needed.
function seasonLabel(s) { return String(s); }

// Scope keys → labels. Mirrors SCOPES in pipeline/build_common.py; the filename
// suffix convention ("" / "-playoffs" / "-all") must match scope_filename().
const SCOPES = [
  { key: "reg",      label: "Regular Season", suffix: "" },
  { key: "playoffs", label: "Playoffs",       suffix: "-playoffs" },
  { key: "all",      label: "All Games",      suffix: "-all" },
];
const scopeSuffix = (key) => (SCOPES.find(s => s.key === key) || SCOPES[0]).suffix;

// fetch() wrapper — returns parsed JSON or null on error
async function loadJSON(path) {
  try {
    const r = await fetch(path);
    if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
    return r.json();
  } catch (e) {
    console.error("loadJSON failed:", path, e);
    return null;
  }
}

// Lazy-load Plotly (4.6MB) on first use instead of eagerly in every <head>.
// Only the shot-density chart needs it, and only after a card/modal opens.
// Returns a promise resolving to window.Plotly; caches so it loads once.
let _plotlyPromise = null;
function ensurePlotly() {
  if (window.Plotly) return Promise.resolve(window.Plotly);
  if (_plotlyPromise) return _plotlyPromise;
  _plotlyPromise = new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = "https://cdn.plot.ly/plotly-2.35.2.min.js";
    s.charset = "utf-8";
    s.onload = () => resolve(window.Plotly);
    s.onerror = () => { _plotlyPromise = null; reject(new Error("Plotly failed to load")); };
    document.head.appendChild(s);
  });
  return _plotlyPromise;
}

// Show an error banner inside any element
function showError(el, msg) {
  if (typeof el === "string") el = document.getElementById(el);
  if (!el) return;
  el.innerHTML = `<div style="color:var(--t1);padding:24px;font-weight:700">${msg}</div>`;
}

// Matches numpy.interp: clamp outside range, linear interpolation inside.
function interp(x, xs, ys) {
  if (x <= xs[0]) return ys[0];
  if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
  for (let i = 0; i < xs.length - 1; i++) {
    if (x >= xs[i] && x <= xs[i + 1]) {
      const t = (x - xs[i]) / (xs[i + 1] - xs[i]);
      return ys[i] + t * (ys[i + 1] - ys[i]);
    }
  }
  return ys[ys.length - 1];
}

// Sign-aware formatting: "+3.2" / "-1.0"
function fmt(v, decimals = 1) {
  const n = Number(v);
  const s = Math.abs(n).toFixed(decimals);
  return n >= 0 ? `+${s}` : `-${s}`;
}
function fmtPlain(v, decimals = 1) { return Number(v).toFixed(decimals); }
function fmtPct(v, decimals = 1) { return v != null ? (Number(v) * 100).toFixed(decimals) : "—"; }

// ── Site navigation (single source of truth) ────────────────────────────────
// Adding a page means editing this array only — each page's <nav> ships with
// just the brand anchor and populateNav() fills in the rest. (Hog Charts needed
// edits to 8 HTML files to add one link before doing this; ARCHITECTURE_REVIEW C1.)
const NAV_LINKS = [
  { href: "index.html",        label: "Home" },
  { href: "net-ratings.html",  label: "Team Stats" },
  { href: "player-stats.html", label: "Player Stats" },
  { href: "lineup-stats.html", label: "Lineups" },
  { href: "onoff.html",        label: "Lineup Builder" },
  { href: "shot-charts.html",  label: "Shot Charts" },
];

function populateNav() {
  const nav = document.querySelector("nav");
  if (!nav || nav.querySelector("a[data-page]")) return;   // absent or already built
  const brand = nav.querySelector(".nav-brand");
  const frag = document.createDocumentFragment();
  NAV_LINKS.forEach(link => {
    const a = document.createElement("a");
    a.href = link.href;
    a.dataset.page = link.page || link.href;
    a.textContent = link.label;
    frag.appendChild(a);
  });
  if (brand && brand.nextSibling) nav.insertBefore(frag, brand.nextSibling);
  else nav.appendChild(frag);
}

// Mark the nav link for the current page active
function markActiveNav() {
  const page = location.pathname.replace(/\/$/, "").split("/").pop() || "index.html";
  document.querySelectorAll("nav a[data-page]").forEach(a => {
    // data-page may list several pages (a hub + its sub-pages) space-separated.
    if (a.dataset.page.split(/\s+/).includes(page)) a.classList.add("active");
  });
}

// Build a responsive nav with a hamburger toggle on phones.
function buildResponsiveNav() {
  const nav = document.querySelector("nav");
  if (!nav || nav.querySelector(".nav-toggle")) return;
  const links = [...nav.querySelectorAll("a:not(.nav-brand)")];
  if (!links.length) return;

  const panel = document.createElement("div");
  panel.className = "nav-links";
  links.forEach(a => panel.appendChild(a));

  const toggle = document.createElement("button");
  toggle.className = "nav-toggle";
  toggle.type = "button";
  toggle.setAttribute("aria-label", "Toggle menu");
  toggle.setAttribute("aria-expanded", "false");
  toggle.innerHTML = "<span></span><span></span><span></span>";

  nav.appendChild(toggle);
  nav.appendChild(panel);

  const setOpen = (open) => {
    nav.classList.toggle("open", open);
    toggle.setAttribute("aria-expanded", String(open));
  };
  toggle.addEventListener("click", () => setOpen(!nav.classList.contains("open")));
  panel.addEventListener("click", e => { if (e.target.closest("a")) setOpen(false); });
  window.matchMedia("(min-width: 701px)").addEventListener("change", e => {
    if (e.matches) setOpen(false);
  });
}

// ── Site footer (single source of truth) ────────────────────────────────────
// Injected on every page so the disclaimer/attribution stays in one place. The
// NBA's Terms of Use permit non-commercial/news use of its stats *with prominent
// attribution*; this satisfies that and disclaims affiliation. We display no NBA
// logos or player photos — only the raw play-by-play facts, turned into our own
// metrics by our own engine.
const FOOTER_HTML = `
  <strong>NBA Charts</strong> is an independent, non-commercial project. It is not
  affiliated with, endorsed by, or sponsored by the National Basketball Association
  or any of its teams. Raw play-by-play data is sourced from
  <a href="https://www.nba.com" rel="nofollow noopener" target="_blank">NBA.com</a>;
  every rating, metric, and chart on this site is computed from those facts by our
  own analytics engine. &ldquo;NBA&rdquo; and all team names are trademarks of their
  respective owners.`;

function populateFooter() {
  if (document.querySelector("footer.site-footer")) return;
  const st = document.createElement("style");
  st.textContent = `
    footer.site-footer { max-width: 1100px; margin: 48px auto 0; padding: 20px 20px 32px;
      border-top: 1px solid var(--line, #e5e7eb); color: var(--muted, #6b7280);
      font-size: .74rem; line-height: 1.55; }
    footer.site-footer a { color: inherit; text-decoration: underline; }`;
  document.head.appendChild(st);
  const f = document.createElement("footer");
  f.className = "site-footer";
  f.innerHTML = FOOTER_HTML;
  document.body.appendChild(f);
}

document.addEventListener("DOMContentLoaded", () => {
  populateNav();          // must run before the responsive wrap + active mark
  buildResponsiveNav();
  markActiveNav();
  populateFooter();
});

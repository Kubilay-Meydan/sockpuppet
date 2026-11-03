/* Fidelity-level schematics: real rows → what the model keeps → puppet rows.
   Shared by the level popover in index.html and the explainer page (levels.html).
   Colors come from the page's --real, --kept, --puppet, --line, --ink and --ink-2 tokens. */
(() => {
  const NS = "http://www.w3.org/2000/svg";
  // Deterministic random numbers, so the picture is the same every time.
  function rng(seed) { return () => { seed |= 0; seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  const normal = (r) => { let u = 0; while (!u) u = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r()); };
  const phi = (x) => { const t = 1 / (1 + 0.2316419 * Math.abs(x)); const d = 0.3989423 * Math.exp(-x * x / 2);
    const p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274)))); return x > 0 ? 1 - p : p; };
  const pearson = (a, b) => { const n = a.length, ma = a.reduce((s, x) => s + x) / n, mb = b.reduce((s, x) => s + x) / n;
    let sab = 0, saa = 0, sbb = 0; for (let i = 0; i < n; i++) { sab += (a[i] - ma) * (b[i] - mb); saa += (a[i] - ma) ** 2; sbb += (b[i] - mb) ** 2; }
    return sab / Math.sqrt(saa * sbb); };

  // Example table: 36 patients, blood pressure rising with age.
  const N = 36, AGE = [25, 75], BP = [90, 175], BINS = 9;
  const r0 = rng(7);
  const real = Array.from({ length: N }, () => {
    const age = Math.round(Math.min(73, Math.max(27, 52 + 11 * normal(r0))));
    const bp = Math.round(Math.min(172, Math.max(93, 68 + 1.18 * age + 9 * normal(r0))));
    return { age, bp };
  });
  const ages = real.map((p) => p.age), bps = real.map((p) => p.bp);
  const binOf = (v, [lo, hi]) => Math.min(BINS - 1, Math.max(0, Math.floor((v - lo) / (hi - lo) * BINS)));
  const inBin = (b, [lo, hi], r) => lo + (b + 0.15 + 0.7 * r()) * (hi - lo) / BINS;
  const range = (a) => [Math.min(...a), Math.max(...a)];

  function puppets(level) {
    const r = rng({ shape: 11, marginals: 12, joint: 13 }[level]);
    if (level === "shape") {
      const [a0, a1] = range(ages), [b0, b1] = range(bps);
      return Array.from({ length: N }, () => ({ age: a0 + r() * (a1 - a0), bp: b0 + r() * (b1 - b0) }));
    }
    const pick = (vals, rangeOf, u) => { const s = [...vals].sort((x, y) => x - y);
      return inBin(binOf(s[Math.min(N - 1, Math.floor(u * N))], rangeOf), rangeOf, r); };
    if (level === "marginals") return Array.from({ length: N }, () => ({ age: pick(ages, AGE, r()), bp: pick(bps, BP, r()) }));
    // Joint: correlated normal scores through each column's distribution (a Gaussian copula).
    const rho = 0.82;
    return Array.from({ length: N }, () => { const z1 = normal(r), z2 = rho * z1 + Math.sqrt(1 - rho * rho) * normal(r);
      return { age: pick(ages, AGE, phi(z1)), bp: pick(bps, BP, phi(z2)) }; });
  }

  // Geometry: three panels in a 900 × 260 strip.
  const P = { real: 0, kept: 320, puppet: 640 };
  const X0 = 40, X1 = 250, Y0 = 34, Y1 = 204;
  const sx = (p, age) => p + X0 + (age - AGE[0]) / (AGE[1] - AGE[0]) * (X1 - X0);
  const sy = (bp) => Y1 - (bp - BP[0]) / (BP[1] - BP[0]) * (Y1 - Y0);
  const hx = (v, rg) => P.kept + X0 + (binOf(v, rg) + 0.5) * (X1 - X0) / BINS;
  const hxRange = (v, rg) => P.kept + X0 + (v - rg[0]) / (rg[1] - rg[0]) * (X1 - X0);
  const HBASE = { age: 108, bp: 204 }, STEP = 7, BAR = { age: 86, bp: 176 };

  const el = (name, attrs, parent, text) => { const e = document.createElementNS(NS, name);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); if (text !== undefined) e.textContent = text; if (parent) parent.appendChild(e); return e; };
  const dot = (g, x, y, color, r = 3.6) => el("circle", { cx: x, cy: y, r, fill: color }, g);

  function axes(g, p, label) {
    el("text", { x: p + X0, y: 16, class: "lv-title" }, g, label);
    el("line", { x1: p + X0, y1: Y1, x2: p + X1, y2: Y1, stroke: "var(--line)" }, g);
    el("line", { x1: p + X0, y1: Y0, x2: p + X0, y2: Y1, stroke: "var(--line)" }, g);
    el("text", { x: p + X1, y: Y1 + 16, "text-anchor": "end", class: "lv-num" }, g, "age →");
    el("text", { x: p + X0 - 8, y: Y0 + 4, "text-anchor": "end", class: "lv-num" }, g, "BP");
    for (const a of [30, 50]) el("text", { x: sx(p, a), y: Y1 + 16, "text-anchor": "middle", class: "lv-num" }, g, a);
  }
  function arrow(g, x, label) {
    el("line", { x1: x, y1: 120, x2: x + 34, y2: 120, stroke: "var(--ink-2)", "stroke-width": 1.5 }, g);
    el("path", { d: `M${x + 34} 115 L${x + 41} 120 L${x + 34} 125 Z`, fill: "var(--ink-2)" }, g);
    el("text", { x: x + 20, y: 108, "text-anchor": "middle", class: "lv-num" }, g, label);
  }

  // Draw one level into an <svg>; returns a scene for play().
  function build(svg, level) {
    svg.innerHTML = "";
    svg.setAttribute("viewBox", "0 0 900 250");
    const pup = puppets(level);
    const g = el("g", {}, svg);
    axes(g, P.real, "Real table");
    const realDots = el("g", {}, g);
    real.forEach((p) => dot(realDots, sx(P.real, p.age), sy(p.bp), "var(--real)"));
    el("text", { x: P.real + X0, y: 238, class: "lv-stat" }, g, `r = ${pearson(ages, bps).toFixed(2)}`);
    arrow(g, 268, "learn");
    arrow(g, 588, "draw");
    el("text", { x: P.kept + X0, y: 16, class: "lv-title" }, g, "What's kept");
    const kept = el("g", {}, g);
    const slots = { age: [], bp: [] };   // where each real value lands, per real row
    if (level === "shape") {
      for (const [key, rg, vals] of [["age", AGE, ages], ["bp", BP, bps]]) {
        const [lo, hi] = range(vals), y = BAR[key];
        el("line", { x1: hxRange(lo, rg), y1: y, x2: hxRange(hi, rg), y2: y, stroke: "var(--kept)", "stroke-width": 3, "stroke-linecap": "round" }, kept);
        for (const v of [lo, hi]) {
          el("line", { x1: hxRange(v, rg), y1: y - 7, x2: hxRange(v, rg), y2: y + 7, stroke: "var(--kept)", "stroke-width": 2 }, kept);
          el("text", { x: hxRange(v, rg), y: y + 22, "text-anchor": "middle", class: "lv-num" }, kept, v);
        }
        el("text", { x: P.kept + X0, y: y - 16, class: "lv-num" }, kept, key === "age" ? "age · integer · range" : "blood pressure · range");
        real.forEach((p) => slots[key].push([hxRange(p[key], rg), y]));
      }
      el("text", { x: P.kept + X0, y: 238, class: "lv-stat" }, g, "types and ranges");
    } else {
      for (const [key, rg] of [["age", AGE], ["bp", BP]]) {
        const fill = {};
        real.forEach((p) => { const b = binOf(p[key], rg); fill[b] = (fill[b] || 0) + 1;
          slots[key].push([hx(p[key], rg), HBASE[key] - (fill[b] - 0.5) * STEP]); });
        el("line", { x1: P.kept + X0, y1: HBASE[key] + 1, x2: P.kept + X1, y2: HBASE[key] + 1, stroke: "var(--line)" }, kept);
        el("text", { x: P.kept + X1, y: HBASE[key] + 14, "text-anchor": "end", class: "lv-num" }, kept, key === "age" ? "age" : "blood pressure");
        slots[key].forEach(([x, y]) => dot(kept, x, y, "var(--kept)", 3.2));
      }
      el("text", { x: P.kept + X0, y: 238, class: "lv-stat" }, g, level === "joint" ? "spreads + link ρ 0.82" : "spreads, separately");
    }
    axes(g, P.puppet, "Puppet");
    const pupDots = el("g", {}, g);
    pup.forEach((p) => dot(pupDots, sx(P.puppet, p.age), sy(p.bp), "var(--puppet)"));
    el("text", { x: P.puppet + X0, y: 238, class: "lv-stat" }, g, `r = ${pearson(pup.map((p) => p.age), pup.map((p) => p.bp)).toFixed(2)}`);
    const fly = el("g", {}, svg);
    return { pup, slots, kept, pupDots, fly, level, run: 0 };
  }

  const T = (x, y) => `translate(${x}px, ${y}px)`;
  function move(scene, from, to, delay, dur, color, fadeOut) {
    const c = el("circle", { cx: 0, cy: 0, r: 3.6, fill: color }, scene.fly);
    return c.animate([{ transform: T(...from), opacity: 1 }, { transform: T(...to), opacity: fadeOut ? 0 : 1 }],
      { duration: dur, delay, easing: "cubic-bezier(.45,.05,.25,1)", fill: "both" }).finished.catch(() => {});
  }
  const pause = (ms) => new Promise((r) => setTimeout(r, ms));

  // Stop an animation and show the finished picture.
  function reset(scene) {
    scene.run++;
    scene.fly.innerHTML = "";
    scene.kept.style.opacity = 1;
    scene.pupDots.style.opacity = 1;
  }

  // Real rows split into column values that land in the model, then puppet rows are put together from it.
  async function play(scene, { stagger = 28, dur = 850 } = {}) {
    if (window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches) return reset(scene);
    reset(scene);
    const run = scene.run, level = scene.level, s = scene;
    s.kept.style.opacity = level === "shape" ? 1 : 0;
    s.pupDots.style.opacity = 0;
    const one = [];
    real.forEach((p, i) => {
      const from = [sx(P.real, p.age), sy(p.bp)];
      one.push(move(s, from, s.slots.age[i], i * stagger, dur, "var(--real)", level === "shape"));
      one.push(move(s, from, s.slots.bp[i], i * stagger + 60, dur, "var(--real)", level === "shape"));
    });
    await Promise.all(one);
    if (run !== s.run) return;
    s.fly.innerHTML = "";
    s.kept.style.opacity = 1;
    await pause(300);
    if (run !== s.run) return;
    const src = (key, v, rg) => {
      if (level === "shape") return [hxRange(v, rg), BAR[key]];
      const bin = binOf(v, rg), options = s.slots[key].filter((_, i) => binOf(real[i][key], rg) === bin);
      return options.length ? options[Math.floor(Math.abs(Math.sin(v * 97.1)) * options.length)] : [hx(v, rg), HBASE[key]];
    };
    const two = [];
    s.pup.forEach((p, i) => {
      const to = [sx(P.puppet, p.age), sy(p.bp)];
      two.push(move(s, src("age", p.age, AGE), to, i * stagger, dur, "var(--puppet)"));
      two.push(move(s, src("bp", p.bp, BP), to, i * stagger, dur, "var(--puppet)"));
    });
    await Promise.all(two);
    if (run !== s.run) return;
    reset(s);
  }

  window.SockLevels = { build, play, reset };
})();

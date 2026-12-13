// A small canvas line chart: crisp on retina, redraws cheaply every frame during playback.
// lines: [{ y:[...], color, width, dash, label }], x shared. upTo: draw only x <= upTo.
export function lineChart(canvas, { x, lines, yRange, yLabel, xLabel = "", upTo = Infinity, cursor = null,
  endLabels = true, pad = { l: 44, r: endLabels ? 108 : 12, t: 8, b: xLabel ? 40 : 20 }, fill = null, hoverX = null, bands = null, spans = null, spanLabels = false }) {
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth, H = canvas.clientHeight;
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
  }
  const c = canvas.getContext("2d");
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  c.clearRect(0, 0, W, H);
  const css = getComputedStyle(canvas);
  const ink3 = css.getPropertyValue("--ink3").trim() || "#98989d";
  const ink4 = css.getPropertyValue("--ink4").trim() || "#636366";
  const grid = css.getPropertyValue("--grid").trim() || "#222225";
  const xMax = x.at(-1) || 1;
  const [y0, y1] = yRange;
  const px = (v) => pad.l + (v / xMax) * (W - pad.l - pad.r);
  const py = (v) => pad.t + (1 - (v - y0) / (y1 - y0)) * (H - pad.t - pad.b);
  c.font = "11px -apple-system, BlinkMacSystemFont, system-ui, sans-serif";
  c.textBaseline = "middle";
  // y grid
  const step = niceStep((y1 - y0) / 4);
  c.fillStyle = ink4; c.strokeStyle = grid; c.lineWidth = 1;
  for (let v = Math.ceil(y0 / step) * step; v <= y1; v += step) {
    c.beginPath(); c.moveTo(pad.l, Math.round(py(v)) + 0.5); c.lineTo(W - pad.r, Math.round(py(v)) + 0.5); c.stroke();
    c.textAlign = "right"; c.fillText(String(Math.round(v)), pad.l - 8, py(v));
  }
  // zone bands behind everything, each labelled at the left edge of the plot
  if (bands) {
    for (const B of bands) {
      const top = py(Math.min(B.hi, y1)), bot = py(Math.max(B.lo, y0));
      if (bot <= top) continue;
      c.globalAlpha = 0.09; c.fillStyle = B.color; c.fillRect(pad.l, top, W - pad.l - pad.r, bot - top);
      c.globalAlpha = 0.9; c.textAlign = "left"; c.fillText(B.label, pad.l + 4, (top + bot) / 2);
    }
    c.globalAlpha = 1; c.fillStyle = ink4;
  }
  // hills and stops: a faint column, named along the top when there is room
  if (spans) {
    let free = -Infinity;                            // labels never overlap: skip one that would
    for (const S of spans) {
      const a = px(S.x0), b = Math.max(px(S.x1), a + 2);
      c.fillStyle = S.kind === "stop" ? "rgba(152,152,157,0.14)" : "rgba(152,152,157,0.08)";
      c.fillRect(a, pad.t, b - a, H - pad.t - pad.b);
      if (spanLabels && a + 3 >= free && a + 3 + c.measureText(S.text).width <= W - pad.r) { free = a + 3 + c.measureText(S.text).width + 8; c.fillStyle = ink3; c.textAlign = "left"; c.textBaseline = "top"; c.fillText(S.text, a + 3, pad.t + 2); c.textBaseline = "middle"; }
    }
    c.fillStyle = ink4;
  }
  // x ticks in minutes
  const xs = niceStep(xMax / 6);
  c.textAlign = "center"; c.textBaseline = "top";
  for (let v = 0; v <= xMax + 1e-9; v += xs) c.fillText(String(Math.round(v)), px(v), H - pad.b + 6);
  if (xLabel) { c.fillStyle = ink3; c.textBaseline = "bottom"; c.fillText(xLabel, pad.l + (W - pad.l - pad.r) / 2, H - 2); }
  if (yLabel) { c.save(); c.fillStyle = ink3; c.translate(11, pad.t + (H - pad.t - pad.b) / 2); c.rotate(-Math.PI / 2);
    c.textAlign = "center"; c.textBaseline = "middle"; c.fillText(yLabel, 0, 0); c.restore(); }
  // series
  let n = 0; while (n < x.length && x[n] <= upTo) n++;
  const ends = [];
  for (const L of lines) {
    c.strokeStyle = L.color; c.lineWidth = L.width ?? 2; c.setLineDash(L.dash ?? []); c.lineJoin = "round";
    c.beginPath(); let on = false, last = null;
    for (let i = 0; i < n; i++) {
      const v = L.y[i];
      if (!Number.isFinite(v)) { on = false; continue; }
      const X = px(x[i]), Y = py(Math.min(Math.max(v, y0), y1));
      on ? c.lineTo(X, Y) : c.moveTo(X, Y); on = true; last = Y;
    }
    c.stroke(); c.setLineDash([]);
    if (fill && L === lines[0] && n > 1) {
      c.lineTo(px(x[n - 1]), py(y0)); c.lineTo(px(x[0]), py(y0)); c.closePath();
      c.fillStyle = fill; c.fill();
    }
    if (L.label && last != null) ends.push({ y: last, text: L.label, color: L.color });
  }
  // end labels, nudged apart so they never overlap
  if (endLabels && ends.length) {
    ends.sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 14);
    c.textAlign = "left"; c.textBaseline = "middle"; c.font = "500 12px -apple-system, BlinkMacSystemFont, system-ui, sans-serif";
    const xEnd = px(x[Math.max(n - 1, 0)]) + 8;
    for (const e of ends) { c.fillStyle = e.color; c.fillText(e.text, Math.min(xEnd, W - pad.r + 8), e.y); }
  }
  const mark = cursor ?? hoverX;
  if (mark != null) {
    c.strokeStyle = ink4; c.lineWidth = 1;
    c.beginPath(); c.moveTo(Math.round(px(mark)) + 0.5, pad.t); c.lineTo(Math.round(px(mark)) + 0.5, H - pad.b); c.stroke();
  }
  return { px, py, xMax, pad, W, H, invert: (clientX) => {
    const r = canvas.getBoundingClientRect();
    return Math.min(Math.max(((clientX - r.left - pad.l) / (W - pad.l - pad.r)) * xMax, 0), xMax);
  } };
}

function niceStep(raw) {
  const p = 10 ** Math.floor(Math.log10(raw || 1));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= raw) return m * p;
  return 10 * p;
}

// Index of the last sample at or before t.
export function indexAt(x, t) {
  let lo = 0, hi = x.length - 1;
  if (t < x[0]) return -1;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (x[m] <= t) lo = m; else hi = m - 1; }
  return lo;
}

export function hrRange(p) {
  const all = [...p.hr, ...p.population, ...p.personalised].filter((v) => Number.isFinite(v) && v > 30);
  const lo = Math.min(...all), hi = Math.max(...all);
  return [Math.floor((lo - 5) / 10) * 10, Math.ceil((hi + 5) / 10) * 10];
}

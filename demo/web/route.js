// The run's GPS trace, drawn locally (no map tiles: those would tell a map server where people run).
// Coloured by heart rate up to the playback point, grey after it; a ringed dot marks "now".
export function drawRoute(canvas, { lat, lon, hr, upTo, hover = null, colorOf = null }) {
  const dpr = window.devicePixelRatio || 1, W = canvas.clientWidth, H = canvas.clientHeight;
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
  }
  const c = canvas.getContext("2d");
  c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, W, H);
  const css = getComputedStyle(canvas), v = (n, d) => css.getPropertyValue(n).trim() || d;
  const pts = project(lat, lon, W, H, 16);
  if (!pts.valid) return { nearest: () => -1 };
  const okHr = hr.filter((h) => h > 30);
  const lo = Math.min(...okHr), hi = Math.max(...okHr);
  // the whole route, quiet
  c.lineCap = "round"; c.lineJoin = "round";
  c.strokeStyle = v("--rule", "#2a2a2d"); c.lineWidth = 4; path(c, pts, 0, pts.x.length - 1); c.stroke();
  // the part already run, coloured by heart rate (low = ink grey, high = heart-rate red)
  const n = Math.min(upTo, pts.x.length - 1);
  c.lineWidth = 3.5;
  for (let i = 1; i <= n; i++) {
    if (!pts.ok[i] || !pts.ok[i - 1]) continue;
    const k = Math.min(Math.max(((hr[i] ?? lo) - lo) / Math.max(hi - lo, 1), 0), 1);
    c.strokeStyle = colorOf ? colorOf(i) : mix([110, 110, 115], [255, 90, 82], k);
    c.beginPath(); c.moveTo(pts.x[i - 1], pts.y[i - 1]); c.lineTo(pts.x[i], pts.y[i]); c.stroke();
  }
  // start, and the current point as concentric rings
  const s = pts.ok.indexOf(true);
  c.fillStyle = v("--ink3", "#98989d"); c.beginPath(); c.arc(pts.x[s], pts.y[s], 3, 0, 7); c.fill();
  if (hover != null && hover >= 0 && pts.ok[hover]) {
    c.strokeStyle = v("--ink", "#f2f2f7"); c.lineWidth = 2; c.beginPath(); c.arc(pts.x[hover], pts.y[hover], 7, 0, 7); c.stroke();
  }
  const at = n;
  if (at >= 0 && pts.ok[at]) {
    c.fillStyle = "rgba(242,242,247,.16)"; c.beginPath(); c.arc(pts.x[at], pts.y[at], 10, 0, 7); c.fill();
    c.fillStyle = v("--ink", "#f2f2f7"); c.beginPath(); c.arc(pts.x[at], pts.y[at], 5, 0, 7); c.fill();
  }
  return {
    at: (i) => (pts.ok[i] ? { x: pts.x[i], y: pts.y[i] } : null),
    nearest(clientX, clientY) {                       // index of the route point closest to a click
      const r = canvas.getBoundingClientRect(), x = clientX - r.left, y = clientY - r.top;
      let best = -1, d = Infinity;
      for (let i = 0; i < pts.x.length; i++) {
        if (!pts.ok[i]) continue;
        const e = (pts.x[i] - x) ** 2 + (pts.y[i] - y) ** 2;
        if (e < d) { d = e; best = i; }
      }
      return d <= 24 ** 2 ? best : -1;
    },
  };
}

function project(lat, lon, W, H, pad) {
  const ok = lat.map((a, i) => Number.isFinite(a) && Number.isFinite(lon[i]) && !(a === 0 && lon[i] === 0));
  const la = lat.filter((_, i) => ok[i]), lo = lon.filter((_, i) => ok[i]);
  if (la.length < 2) return { valid: false };
  const k = Math.cos((((Math.min(...la) + Math.max(...la)) / 2) * Math.PI) / 180);   // metres east vs north
  const xs = lon.map((v) => v * k), ys = lat;
  const x0 = Math.min(...lo) * k, x1 = Math.max(...lo) * k, y0 = Math.min(...la), y1 = Math.max(...la);
  const s = Math.min((W - 2 * pad) / Math.max(x1 - x0, 1e-9), (H - 2 * pad) / Math.max(y1 - y0, 1e-9));
  const ox = (W - (x1 - x0) * s) / 2, oy = (H - (y1 - y0) * s) / 2;
  return { valid: true, ok, x: xs.map((v) => ox + (v - x0) * s), y: ys.map((v) => H - oy - (v - y0) * s) };
}

function path(c, p, a, b) {
  c.beginPath(); let on = false;
  for (let i = a; i <= b; i++) { if (!p.ok[i]) { on = false; continue; } on ? c.lineTo(p.x[i], p.y[i]) : c.moveTo(p.x[i], p.y[i]); on = true; }
}
const mix = (a, b, k) => `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * k)).join(",")})`;

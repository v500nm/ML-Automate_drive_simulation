"""Zero-dependency visualizer for CNN (T4) and PPO (T9/T17) training logs & neural nets.

Generates a self-contained `logs/learning_dashboard.html` with:
1. Animated HTML5 Canvas Neural Network node-and-edge graph (live signal pulses,
   positive/negative weighted connections, active neuron glow, epoch/step scrubber).
2. Inline SVG loss/MAE/reward training curves from CSV logs.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
from pathlib import Path

SPARK_CHARS = " .:-=+*#%@"

DEFAULT_LAYERS = [
    {"name": "Input (Ego Patch)", "nodes": 8},
    {"name": "Conv1 (8 ch)", "nodes": 8},
    {"name": "Conv2 (16 ch)", "nodes": 16},
    {"name": "FC1 (16)", "nodes": 16},
    {"name": "FC2 (8)", "nodes": 8},
    {"name": "Out [e_y, e_psi]", "nodes": 2},
]


def load_real_inference_probe(root: Path) -> dict | None:
    """Run real forward passes on models/detector.pt across road scenarios; return weights + activations."""
    pt_path = root / "models" / "detector.pt"
    if not pt_path.is_file():
        return None
    try:
        import sys
        import torch
        import torch.nn.functional as F
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from ai.detector import RoadDetector
        from sim.config import CarState
        from sim.sensors import ego_patch
        from sim.track import Track
    except Exception:
        return None

    try:
        model = RoadDetector()
        model.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))
        model.eval()
    except Exception:
        return None

    total_params = sum(p.numel() for p in model.parameters())
    track = Track()
    scenarios_spec = [
        ("Center Left Lane (e_y=+2.5m, 0°)", 2.5, 0.0),
        ("Road Center (e_y=0.0m, 0°)", 0.0, 0.0),
        ("Right Lane (e_y=-2.5m, 0°)", -2.5, 0.0),
        ("Slight Drift Right (-1.0m, -6°)", -1.0, -0.105),
        ("Hard Drift Right (-3.5m, -14°)", -3.5, -0.244),
        ("Hard Drift Left (+3.8m, +14°)", 3.8, 0.244),
    ]

    # Sample weight matrices between our 6 display layers
    raw_weights = [
        model.conv1.weight.detach().float().reshape(8, -1),
        model.conv2.weight.detach().float().mean(dim=(2, 3)),
        model.fc1.weight.detach().float().reshape(16, -1),
        model.fc2.weight.detach().float(),
        model.fc3.weight.detach().float(),
    ]
    mats: list[list[list[float]]] = []
    for l_idx, w_mat in enumerate(raw_weights):
        n_src = DEFAULT_LAYERS[l_idx]["nodes"]
        n_dst = DEFAULT_LAYERS[l_idx + 1]["nodes"]
        scale = float(w_mat.abs().max().clamp(min=1e-6))
        mat = []
        for i in range(n_src):
            ci = int(i * w_mat.shape[1] / max(n_src, 1))
            mat.append([round(float(w_mat[int(j * w_mat.shape[0] / max(n_dst, 1)), ci] / scale), 4) for j in range(n_dst)])
        mats.append(mat)

    probes = []
    with torch.no_grad():
        for label, y_val, psi_val in scenarios_spec:
            st = CarState(x=50.0, y=y_val, psi=psi_val, v=18.0, steer=0.0, gear=1, rpm=5000.0, skid=False, rolled=False)
            patch = ego_patch(track, st)
            x0 = torch.tensor(patch, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
            in_acts = [round(float(x0[0, 0, :, int(k * 64 / 8)].mean()), 3) for k in range(8)]

            c1 = F.relu(model.conv1(x0))
            a1 = [round(float(v), 3) for v in c1[0].mean(dim=(1, 2)).tolist()]
            p1 = F.max_pool2d(c1, 2)

            c2 = F.relu(model.conv2(p1))
            a2 = [round(float(v), 3) for v in c2[0].mean(dim=(1, 2)).tolist()]
            p2 = F.max_pool2d(c2, 2)

            c3 = F.relu(model.conv3(p2))
            p3 = F.max_pool2d(c3, 2).view(1, -1)

            f1 = F.relu(model.fc1(p3))
            a3 = [round(float(v), 3) for v in f1[0].tolist()]
            f2 = F.relu(model.fc2(f1))
            a4 = [round(float(v), 3) for v in f2[0].tolist()]
            out = model.fc3(f2)
            a5 = [round(float(v), 3) for v in out[0].tolist()]

            # Count active parameters (conv/linear weights whose output neuron/channel fired > 0)
            active_params = (
                int((c1[0].sum(dim=(1, 2)) > 0).sum().item()) * (model.conv1.weight.numel() // 8)
                + int((c2[0].sum(dim=(1, 2)) > 0).sum().item()) * (model.conv2.weight.numel() // 16)
                + int((c3[0].sum(dim=(1, 2)) > 0).sum().item()) * (model.conv3.weight.numel() // 32)
                + int((f1[0] > 0).sum().item()) * (model.fc1.weight.numel() // 16)
                + int((f2[0] > 0).sum().item()) * (model.fc2.weight.numel() // 8)
                + model.fc3.weight.numel()
            )
            probes.append({
                "label": label,
                "pred_ey": a5[0],
                "pred_epsi": a5[1],
                "active_params": active_params,
                "total_params": total_params,
                "acts": [in_acts, a1, a2, a3, a4, a5],
            })

    return {"total_params": total_params, "weights": mats, "probes": probes}


def load_csv_series(path: Path) -> tuple[list[str], list[dict[str, float]]]:
    """Load numeric columns from a CSV log file."""
    if not path.is_file():
        return [], []
    rows: list[dict[str, float]] = []
    headers: list[str] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return [], []
        headers = [h.strip() for h in reader.fieldnames if h]
        for raw in reader:
            parsed: dict[str, float] = {}
            for k in headers:
                val = (raw.get(k) or "").strip()
                if not val:
                    continue
                try:
                    num = float(val)
                except ValueError:
                    continue
                if math.isfinite(num):
                    parsed[k] = num
            if parsed:
                rows.append(parsed)
    return headers, rows


def load_nn_snapshots(log_dir: Path) -> list[dict]:
    """Load optional `nn_snapshots.jsonl` weight/activation snapshots, or synthesize from CSV."""
    snap_path = log_dir / "nn_snapshots.jsonl"
    if snap_path.is_file():
        snaps = []
        for line in snap_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                snaps.append(json.loads(line))
        if snaps:
            return snaps

    # Build deterministic snapshots from available CSV metrics so node/edge learning animates
    det_csv = log_dir / "detector_metrics.csv"
    ppo_csv = log_dir / "ppo_progress.csv"
    _, det_rows = load_csv_series(det_csv)
    _, ppo_rows = load_csv_series(ppo_csv)
    source_rows = ppo_rows or det_rows
    if not source_rows:
        return [{"label": "Init (untrained)", "loss": 1.0, "reward": 0.0, "step": 0}]
    snaps = []
    for i, r in enumerate(source_rows):
        step = int(r.get("step", r.get("epoch", i + 1)))
        loss = float(r.get("train_loss", r.get("policy_loss", 0.5 / (i + 1))))
        mae_y = r.get("val_mae_ey")
        mae_p = r.get("val_mae_epsi")
        rew = r.get("ep_rew_mean")
        info = f"Epoch {step} · loss={loss:.4f}" if mae_y is not None else f"Step {step} · loss={loss:.4f}"
        if mae_y is not None and mae_p is not None:
            info += f" · val_mae_ey={float(mae_y):.4f}m · val_mae_epsi={float(mae_p):.4f}"
        elif rew is not None:
            info += f" · reward={float(rew):.2f}"
        snaps.append({"label": f"Step {step}", "info": info, "step": step, "loss": loss})
    return snaps


def sparkline(values: list[float], width: int = 40) -> str:
    """Render a compact ASCII sparkline for a numeric series."""
    if not values:
        return "(no data)"
    if len(values) > width:
        step = len(values) / width
        values = [values[int(i * step)] for i in range(width)]
    lo, hi = min(values), max(values)
    span = hi - lo
    if span <= 1e-12:
        return SPARK_CHARS[len(SPARK_CHARS) // 2] * len(values)
    return "".join(
        SPARK_CHARS[max(0, min(len(SPARK_CHARS) - 1, int((v - lo) / span * (len(SPARK_CHARS) - 1))))]
        for v in values
    )


def _svg_chart(title: str, xs: list[float], ys: list[float], color: str = "#38bdf8") -> str:
    """Build an inline SVG line chart for one metric series."""
    w, h, pad = 440, 150, 28
    if len(xs) < 2 or len(ys) < 2:
        return f"<div class='card'><h3>{html.escape(title)}</h3><p>Insufficient points</p></div>"
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    x_span = max(x_max - x_min, 1e-9)
    y_span = max(y_max - y_min, 1e-9)
    pts = " ".join(
        f"{pad + (x - x_min) / x_span * (w - 2 * pad):.1f},"
        f"{(h - pad) - (y - y_min) / y_span * (h - 2 * pad):.1f}"
        for x, y in zip(xs, ys)
    )
    return (
        f"<div class='card'>"
        f"<h3>{html.escape(title)}</h3>"
        f"<div class='meta'>min={y_min:.4g} · max={y_max:.4g} · latest={ys[-1]:.4g}</div>"
        f"<svg viewBox='0 0 {w} {h}' width='100%' height='{h}'>"
        f"<rect x='{pad}' y='{pad}' width='{w-2*pad}' height='{h-2*pad}' fill='#0f172a' stroke='#334155'/>"
        f"<polyline fill='none' stroke='{color}' stroke-width='2.2' points='{pts}'/>"
        f"</svg></div>"
    )


def _nn_canvas_block(snapshots: list[dict], probe_data: dict | None = None) -> str:
    """Return HTML + JS for a live PyTorch-driven neural network canvas (zero fake pulse loops)."""
    layers_json = json.dumps(DEFAULT_LAYERS)
    snaps_json = json.dumps(snapshots)
    weights_json = json.dumps(probe_data["weights"] if probe_data else None)
    probes_json = json.dumps(probe_data["probes"] if probe_data else [])
    src_tag = (
        f"LIVE PYTORCH INFERENCE (models/detector.pt · {probe_data['total_params']:,} params)"
        if probe_data
        else "SIMULATED WEIGHTS (no checkpoint yet)"
    )
    opts = "".join(
        f"<option value='{idx}'>{html.escape(p['label'])}</option>"
        for idx, p in enumerate(probe_data["probes"])
    ) if probe_data else "<option value='0'>No live model</option>"
    return f"""
<div class='nn-panel'>
  <div class='nn-head'>
    <div>
      <h2>Live Neural Network &amp; Active Params — {src_tag}</h2>
      <div class='meta' id='nn-status'>Loading network...</div>
    </div>
    <div class='controls'>
      <button id='btn-play'>Pause</button>
      <label>Input Scene: <select id='scene-select'>{opts}</select></label>
      <label>Epoch: <input id='step-slider' type='range' min='0' max='{max(0, len(snapshots)-1)}' value='{max(0, len(snapshots)-1)}'></label>
    </div>
  </div>
  <canvas id='nn-canvas' width='1120' height='440'></canvas>
  <div class='legend'>
    <span><i style='background:#38bdf8'></i> Active neuron / +w</span>
    <span><i style='background:#f43f5e'></i> Negative weight (-w)</span>
    <span><i style='background:#475569'></i> Inactive (ReLU = 0)</span>
  </div>
</div>
<script>
const LAYERS = {layers_json};
const SNAPS = {snaps_json};
const REAL_W = {weights_json};
const PROBES = {probes_json};
const canvas = document.getElementById('nn-canvas');
const ctx = canvas.getContext('2d');
const slider = document.getElementById('step-slider');
const sceneSel = document.getElementById('scene-select');
const playBtn = document.getElementById('btn-play');
const statusEl = document.getElementById('nn-status');
let snapIdx = Number(slider.value) || 0;
let probeIdx = 0;
let playing = true;

function seeded(i, j, s) {{
  const x = Math.sin(i * 12.9898 + j * 78.233 + s * 3.17) * 43758.5453;
  return (x - Math.floor(x)) * 2 - 1;
}}

const positions = LAYERS.map((layer, li) => {{
  const x = 90 + li * ((canvas.width - 180) / (LAYERS.length - 1));
  const gap = Math.min(24, (canvas.height - 90) / Math.max(layer.nodes, 1));
  const startY = canvas.height / 2 - ((layer.nodes - 1) * gap) / 2;
  return Array.from({{length: layer.nodes}}, (_, ni) => ({{x, y: startY + ni * gap}}));
}});

playBtn.onclick = () => {{ playing = !playing; playBtn.textContent = playing ? 'Pause' : 'Play'; }};
slider.oninput = (e) => {{ snapIdx = Number(e.target.value); draw(); }};
sceneSel.onchange = (e) => {{ probeIdx = Number(e.target.value); draw(); }};
setInterval(() => {{
  if (playing && PROBES.length > 1) {{
    probeIdx = (probeIdx + 1) % PROBES.length;
    sceneSel.value = String(probeIdx);
    draw();
  }}
}}, 1400);

function draw() {{
  ctx.fillStyle = '#020617';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  const snap = SNAPS[snapIdx] || SNAPS[0];
  const probe = PROBES[probeIdx] || null;

  if (probe) {{
    const pct = ((probe.active_params / probe.total_params) * 100).toFixed(1);
    statusEl.textContent = `${{snap.info}} | Active Params: ${{probe.active_params.toLocaleString()}} / ${{probe.total_params.toLocaleString()}} (${{pct}}%) | Pred: e_y=${{probe.pred_ey.toFixed(3)}}m, e_psi=${{probe.pred_epsi.toFixed(3)}}`;
  }} else {{
    statusEl.textContent = snap.info || `${{snap.label}} · loss=${{Number(snap.loss).toFixed(4)}}`;
  }}

  // Draw real weighted edges scaled by real source neuron activation
  for (let l = 0; l < positions.length - 1; l++) {{
    const src = positions[l], dst = positions[l + 1];
    const srcActs = probe ? probe.acts[l] : null;
    const maxAct = srcActs ? Math.max(0.001, ...srcActs.map(Math.abs)) : 1.0;
    for (let i = 0; i < src.length; i++) {{
      const actNorm = srcActs ? Math.min(1.0, Math.abs(srcActs[i]) / maxAct) : 0.6;
      for (let j = 0; j < dst.length; j++) {{
        const w = (REAL_W && REAL_W[l] && REAL_W[l][i]) ? REAL_W[l][i][j] : seeded(i + l * 31, j + l * 17, snapIdx * 0.25 + 1);
        const mag = Math.abs(w);
        if (mag < 0.08) continue;
        const alpha = 0.08 + mag * (0.15 + 0.70 * actNorm);
        ctx.strokeStyle = w >= 0 ? `rgba(56,189,248,${{alpha.toFixed(2)}})` : `rgba(244,63,94,${{alpha.toFixed(2)}})`;
        ctx.lineWidth = 0.5 + mag * (0.8 + 1.8 * actNorm);
        ctx.beginPath();
        ctx.moveTo(src[i].x, src[i].y);
        ctx.lineTo(dst[j].x, dst[j].y);
        ctx.stroke();
      }}
    }}
  }}

  // Draw real neuron activations
  positions.forEach((nodes, l) => {{
    ctx.fillStyle = '#94a3b8';
    ctx.font = '12px system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(LAYERS[l].name, nodes[0].x, 26);
    const layerActs = probe ? probe.acts[l] : null;
    const maxA = layerActs ? Math.max(0.001, ...layerActs.map(Math.abs)) : 1.0;
    nodes.forEach((pt, i) => {{
      const val = layerActs ? layerActs[i] : 0.5;
      const norm = layerActs ? Math.min(1.0, Math.abs(val) / maxA) : 0.5;
      ctx.fillStyle = norm > 0.02 ? `rgba(56,189,248,${{(0.25 + norm * 0.75).toFixed(2)}})` : '#334155';
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 5.0 + norm * 4.0, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = norm > 0.02 ? '#e2e8f0' : '#475569';
      ctx.lineWidth = 1;
      ctx.stroke();
    }});
  }});
}}
draw();
</script>
"""


def _project_status_html(log_dir: Path) -> str:
    """Summarize real modules, models, and live vs smoke log status on disk."""
    root = Path(__file__).resolve().parent.parent
    has_detector = (root / "ai" / "detector.py").is_file()
    has_sensors = (root / "sim" / "sensors.py").is_file()
    has_det_pt = (root / "models" / "detector.pt").is_file()
    has_ppo_pt = (root / "models" / "p2_smoke.zip").is_file()
    is_smoke = "smoke" in log_dir.parts
    mode_badge = "SMOKE SAMPLE DATA" if is_smoke else "LIVE TRAINING LOGS"
    badge_col = "#d97706" if is_smoke else "#16a34a"
    return (
        "<div class='status-bar'>"
        f"<span class='badge' style='background:{badge_col}'>{mode_badge}</span>"
        f"<span><b>T0–T3:</b> Car/Track/2-Lane GUI Ready (<code>car-demo</code>)</span>"
        f"<span><b>T4 Sensors/CNN:</b> {'Built (training pending)' if (has_sensors and has_detector and not has_det_pt) else ('Trained' if has_det_pt else 'Pending')}</span>"
        f"<span><b>T9 PPO:</b> {'Trained' if has_ppo_pt else 'Pending'}</span>"
        "<button id='btn-car-demo' class='launch-btn' onclick='launchCarDemo()'>Launch Car Demo</button>"
        "</div>"
        "<script>"
        "function launchCarDemo(){"
        "if(location.protocol==='http:'||location.protocol==='https:'){"
        "fetch('/api/launch-demo',{method:'POST'}).catch(()=>{window.location.href='car-demo://run';});"
        "}else{window.location.href='car-demo://run';}"
        "}"
        "</script>"
    )


def build_dashboard(log_dir: Path, out_html: Path) -> dict[str, int]:
    """Scan CSV/JSONL logs under `log_dir`, print summary, and write `out_html`."""
    csv_files = sorted(log_dir.rglob("*.csv"))
    snapshots = load_nn_snapshots(log_dir)
    probe_data = load_real_inference_probe(Path(__file__).resolve().parent.parent)
    sections: list[str] = [_project_status_html(log_dir), _nn_canvas_block(snapshots, probe_data)]
    total_charts = 0
    palette = ["#38bdf8", "#4ade80", "#f43f5e", "#c084fc", "#fb923c"]

    for csv_path in csv_files:
        headers, rows = load_csv_series(csv_path)
        if not rows:
            continue
        x_key = next(
            (k for k in ("step", "time/total_timesteps", "epoch", "episode") if k in headers),
            headers[0],
        )
        rel = csv_path.relative_to(log_dir)
        print(f"\n=== {rel} ({len(rows)} rows, x={x_key}) ===")
        cards: list[str] = []
        for idx, col in enumerate(headers):
            if col == x_key:
                continue
            pairs = [(r[x_key], r[col]) for r in rows if x_key in r and col in r]
            if not pairs:
                continue
            xs = [p[0] for p in pairs]
            ys = [p[1] for p in pairs]
            print(f"  {col:26s}: {sparkline(ys)}  (min={min(ys):.4g}, max={max(ys):.4g}, last={ys[-1]:.4g})")
            cards.append(_svg_chart(f"{rel} :: {col}", xs, ys, palette[idx % len(palette)]))
            total_charts += 1
        if cards:
            sections.append(f"<h2>{html.escape(str(rel))}</h2><div class='grid'>{''.join(cards)}</div>")

    out_html.parent.mkdir(parents=True, exist_ok=True)
    doc = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>Neural Learning &amp; Network Visualizer</title>"
        "<style>body{font-family:system-ui,sans-serif;margin:20px;background:#020617;color:#f8fafc}"
        ".nn-panel{background:#0f172a;border:1px solid #1e293b;border-radius:10px;padding:16px;margin-bottom:20px}"
        ".nn-head{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;margin-bottom:10px}"
        ".controls{display:flex;align-items:center;gap:12px} button{background:#2563eb;color:#fff;border:0;border-radius:6px;padding:6px 14px;cursor:pointer}"
        "canvas{width:100%;height:auto;border-radius:8px;border:1px solid #1e293b;display:block}"
        ".legend{display:flex;gap:18px;font-size:12px;color:#cbd5e1;margin-top:8px}"
        ".legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:14px}"
        ".card{background:#0f172a;border:1px solid #1e293b;border-radius:8px;padding:12px}"
        ".meta{font-size:12px;color:#94a3b8;margin-bottom:6px} h1,h2,h3{margin:0 0 8px 0}"
        ".status-bar{display:flex;flex-wrap:wrap;gap:14px;align-items:center;background:#0f172a;border:1px solid #1e293b;border-radius:8px;padding:10px 14px;margin-bottom:16px;font-size:13px}"
        ".badge{color:#fff;font-weight:700;padding:3px 9px;border-radius:5px;font-size:11px}"
        ".launch-btn{margin-left:auto;background:#16a34a;color:#fff;border:0;border-radius:6px;padding:7px 14px;font-weight:700;cursor:pointer}</style></head>"
        f"<body><h1>Neural Network &amp; Learning Visualizer</h1>{''.join(sections)}</body></html>\n"
    )
    out_html.write_text(doc, encoding="utf-8")
    return {"files": len(csv_files), "charts": total_charts}


def run_smoke(tmp_dir: Path) -> Path:
    """Create sample CNN & PPO CSV logs and render the animated dashboard."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    (tmp_dir / "detector_metrics.csv").write_text(
        "epoch,train_loss,val_mae_ey,val_mae_epsi\n1,0.42,0.51,4.8\n2,0.21,0.28,2.6\n3,0.09,0.12,1.1\n",
        encoding="utf-8",
    )
    (tmp_dir / "ppo_progress.csv").write_text(
        "step,ep_rew_mean,ep_len_mean,policy_loss\n10000,-4.2,120,0.041\n50000,18.5,540,0.025\n100000,62.1,1480,0.014\n",
        encoding="utf-8",
    )
    out_html = tmp_dir / "learning_dashboard.html"
    build_dashboard(tmp_dir, out_html)
    return out_html


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Visualize neural network nodes, weights, and training logs.")
    parser.add_argument("--logs", type=Path, default=Path("logs"), help="Directory containing CSV/JSONL logs")
    parser.add_argument("--out", type=Path, default=Path("logs/learning_dashboard.html"), help="Output HTML path")
    parser.add_argument("--smoke", action="store_true", help="Generate sample logs and dashboard under logs/smoke")
    args = parser.parse_args(argv)

    if args.smoke:
        out = run_smoke(Path("logs/smoke"))
        print(f"\nSmoke dashboard written to {out}")
        return 0

    stats = build_dashboard(args.logs, args.out)
    print(f"\nDashboard written to {args.out} ({stats['files']} CSV files, {stats['charts']} charts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

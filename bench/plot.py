"""Render results/sweep.json as an SVG (no matplotlib dependency).

Two panels: decode t/s vs context length, and vs output length, each with
the QED engine and the mlx-lm greedy baseline overlaid.
"""
import json
from pathlib import Path


def _scale_linear(vals, lo, hi, vmin, vmax):
    if vmax == vmin:
        return [lo for _ in vals]
    return [lo + (hi - lo) * (v - vmin) / (vmax - vmin) for v in vals]


def _log_pos(x, xs):
    # log10 position within a sorted list of tick values
    import math
    return math.log10(x) / math.log10(xs[-1]) if x > 1 else 0.0


def _panel(rows, xkey, ykey, title, xlabel):
    xs = [r[xkey] for r in rows]
    xmin = min(xs)
    xmax = max(xs)
    g = [r["greedy_tps"] for r in rows]
    q = [r["qed_tps"] for r in rows]
    ymin = 0
    ymax = max(max(g), max(q)) * 1.15
    W, H = 460, 240
    ml, mr, mt, mb = 44, 10, 18, 34
    pw = W - ml - mr
    ph = H - mt - mb
    px = [_log_pos(x, xs) * pw for x in xs]
    py_g = [_scale_linear(g, ph, 0, ymin, ymax) for _ in range(len(g))]
    py_g = [ph - (v - ymin) / (ymax - ymin) * ph for v in g]
    py_q = [ph - (v - ymin) / (ymax - ymin) * ph for v in q]
    s = []
    s.append(f'<g transform="translate(0,{mt})">')
    # gridlines + y labels
    for i in range(5):
        yv = ymax * i / 4
        y = ph - (yv - ymin) / (ymax - ymin) * ph
        s.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml+pw}" y2="{y:.1f}" stroke="#ddd"/>')
        s.append(f'<text x="{ml-4}" y="{y+4:.1f}" text-anchor="end" font-size="9" fill="#555">{yv:.0f}</text>')
    # x labels
    for x in xs:
        xp = ml + _log_pos(x, xs) * pw
        s.append(f'<text x="{xp:.1f}" y="{ph+mt+14}" text-anchor="middle" font-size="9" fill="#555">{x}</text>')
    # lines
    def poly(px, py, color):
        pts = " ".join(f"{ml+x:.1f},{y:.1f}" for x, y in zip(px, py))
        return f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"/>'
    s.append(poly(px, py_g, "#888"))
    s.append(poly(px, py_q, "#2b6cb0"))
    # title + axis labels
    s.append(f'<text x="{ml+pw/2:.1f}" y="0" text-anchor="middle" font-size="12" font-weight="bold">{title}</text>')
    s.append(f'<text x="{ml+pw/2:.1f}" y="{H-4}" text-anchor="middle" font-size="10" fill="#555">{xlabel}</text>')
    s.append('</g>')
    return "\n".join(s), max(max(g), max(q))


def main():
    data = json.loads(Path("results/sweep.json").read_text())
    ctx = data["context_sweep"]
    out = data["output_sweep"]
    p1, m1 = _panel(ctx, "context", "qed_tps", "Decode speed vs context (256 out)", "input tokens (context)")
    p2, m2 = _panel(out, "output", "qed_tps", "Decode speed vs output (8k context)", "output tokens")
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="980" height="260" viewBox="0 0 980 260">
<rect width="980" height="260" fill="white"/>
<g transform="translate(10,0)">
{p1}
</g>
<g transform="translate(510,0)">
{p2}
</g>
<g transform="translate(30,246)">
<line x1="0" y1="0" x2="18" y2="0" stroke="#2b6cb0" stroke-width="2"/>
<text x="22" y="3" font-size="10" fill="#555">QED (K=2)</text>
<line x1="90" y1="0" x2="108" y2="0" stroke="#888" stroke-width="2"/>
<text x="112" y="3" font-size="10" fill="#555">mlx-lm greedy</text>
</g>
</svg>'''
    Path("results/sweep.svg").write_text(svg)
    print(f"wrote results/sweep.svg (context max {m1:.0f} t/s, output max {m2:.0f} t/s)")


if __name__ == "__main__":
    main()

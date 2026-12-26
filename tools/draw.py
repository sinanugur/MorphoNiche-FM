"""Rebuild the README plot using only cohort-level MAE."""

from pathlib import Path

from morphoniche.report import changes


def draw():
    colors = ("#086b65", "#af401c")
    values = changes()
    positions = (123, 183)
    marks = []
    for (name, delta), y, color in zip(values.items(), positions, colors, strict=True):
        x = 370 + 53 * delta
        left = delta < 0
        anchor = "end" if left else "start"
        marks.append(f"""
    <text x="30" y="{y + 6}" font-size="18" font-weight="600">{name}</text>
    <path d="M370 {y} H{x:.2f}" stroke="{color}" stroke-width="9"/>
    <circle cx="{x:.2f}" cy="{y}" r="8" fill="{color}"/>
    <text x="{x + (-16 if left else 16):.2f}" y="{y + 6}" fill="{color}" font-size="19" font-weight="700" text-anchor="{anchor}">{delta:+.2f}%</text>""")
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 252" role="img" aria-labelledby="title desc">
  <title id="title">Relative change in error from adding 10% H&amp;E</title>
  <desc id="desc">MAE falls in development and rises in the external cohort.</desc>
  <rect width="800" height="252" fill="#f7f6f1"/>
  <g font-family="system-ui, sans-serif" fill="#1c333c">
    <text x="30" y="39" font-size="23" font-weight="650">What changes when H&amp;E gets 10% of the prediction?</text>
    <text x="30" y="69" font-size="16">Patient-balanced MAE relative to genes alone</text>
    <path d="M370 93 V209" stroke="#66777d" stroke-width="1.5"/>
    <path d="M158 123 H742 M158 183 H742" stroke="#d5dbd9" stroke-dasharray="3 4"/>
{"".join(marks)}
    <g font-size="14" fill="#435860">
      <text x="158" y="232">Lower error</text>
      <text x="370" y="232" text-anchor="middle">0%</text>
      <text x="742" y="232" text-anchor="end">Higher error</text>
    </g>
  </g>
</svg>
"""


if __name__ == "__main__":
    Path("docs/transfer.svg").write_text(draw())

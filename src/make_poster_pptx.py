import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from matplotlib.transforms import Bbox
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Mm, Pt
from lxml import etree

import make_poster as mp

OUT = mp.REPO_ROOT / "materials" / "poster"
FONT = "Pretendard"


def rgb(c):
    r, g, b, a = to_rgba(c)
    return RGBColor(int(r * 255), int(g * 255), int(b * 255)), a


def set_font(run, size, color, bold):
    f = run.font
    f.size, f.bold, f.name = Pt(size), bold, FONT
    f.color.rgb = color
    rpr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rpr, qn(tag))
        el.set("typeface", FONT)


def build_pptx(scale, out):
    fig = mp.build(False)
    ax = fig.axes[0]
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    to_mm = ax.transData.inverted()
    W, H = mp.W, mp.H
    prs = Presentation()
    prs.slide_width, prs.slide_height = Mm(W * scale), Mm(H * scale)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    sh = slide.shapes
    X = lambda x: Mm(x * scale)
    Y = lambda y_top: Mm((H - y_top) * scale)

    def fill_line(shape, fc, ec=None, lw=0.0):
        col, a = rgb(fc)
        if a < 0.01:
            shape.fill.background()
        else:
            shape.fill.solid()
            shape.fill.fore_color.rgb = col
        if ec is None or rgb(ec)[1] < 0.01 or lw <= 0:
            shape.line.fill.background()
        else:
            shape.line.color.rgb = rgb(ec)[0]
            shape.line.width = Pt(lw * scale)
        shape.shadow.inherit = False

    items = sorted(enumerate(ax.patches), key=lambda t: (t[1].get_zorder(), t[0]))
    n_shapes = 0
    for _, p in items:
        if isinstance(p, FancyBboxPatch):
            pad = p.get_boxstyle().pad
            x, y, w, h = p.get_x() - pad, p.get_y() - pad, p.get_width() + 2 * pad, p.get_height() + 2 * pad
            s = sh.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, X(x), Y(y + h), X(w), X(h))
            s.adjustments[0] = min(0.5, pad / max(1e-6, min(w, h)))
        elif isinstance(p, Rectangle):
            x, y, w, h = p.get_x(), p.get_y(), p.get_width(), p.get_height()
            if w >= W - 0.1 and h >= H - 0.1:
                prs.slides[0].background.fill.solid()
                prs.slides[0].background.fill.fore_color.rgb = rgb(p.get_facecolor())[0]
                continue
            s = sh.add_shape(MSO_SHAPE.RECTANGLE, X(x), Y(y + h), X(w), X(h))
        elif isinstance(p, Circle):
            (cx, cy), r = p.center, p.radius
            s = sh.add_shape(MSO_SHAPE.OVAL, X(cx - r), Y(cy + r), X(2 * r), X(2 * r))
        else:
            continue
        fill_line(s, p.get_facecolor(), p.get_edgecolor(), p.get_linewidth())
        if isinstance(p, Circle) and not p.get_fill():
            s.fill.background()
        n_shapes += 1
    for ln in ax.lines:
        xs, ys = ln.get_xdata(), ln.get_ydata()
        if len(xs) < 2:
            continue
        fb = sh.build_freeform(X(xs[0]), Y(ys[0]), scale=1.0)
        fb.add_line_segments([(X(a), Y(b)) for a, b in zip(xs[1:], ys[1:])], close=False)
        s = fb.convert_to_shape()
        s.fill.background()
        s.line.color.rgb = rgb(ln.get_color())[0]
        s.line.width = Pt(ln.get_linewidth() * scale)
        n_shapes += 1

    for im in ax.images:
        x0, x1, y0, y1 = im.get_extent()
        arr = np.asarray(im.get_array())
        buf = io.BytesIO()
        Image.fromarray(arr.astype("uint8")).save(buf, "PNG")
        buf.seek(0)
        sh.add_picture(buf, X(x0), Y(max(y0, y1)), X(x1 - x0), X(abs(y1 - y0)))

    for a in fig.axes[1:]:
        bb = a.get_tightbbox(rend).expanded(1.01, 1.03)
        inch = bb.transformed(fig.dpi_scale_trans.inverted())
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=300 * scale, bbox_inches=inch, facecolor="white")
        buf.seek(0)
        (mx0, my0), (mx1, my1) = to_mm.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        sh.add_picture(buf, X(mx0), Y(my1), X(mx1 - mx0), X(my1 - my0))

    for t in ax.texts:
        if not t.get_text().strip() or not t.get_visible():
            continue
        bb = t.get_window_extent(rend)
        (x0, y0), (x1, y1) = to_mm.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        size = t.get_fontsize() * scale
        tb = sh.add_textbox(X(x0 - 1), Y(y1 + 0.6), X(x1 - x0 + 2 + size * 0.15), X(y1 - y0 + 1.2))
        tf = tb.text_frame
        tf.word_wrap = False
        tf.auto_size = None
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
            setattr(tf, side, 0)
        col = rgb(t.get_color())[0]
        bold = t.get_fontweight() in ("bold", "semibold", 600, 700, "heavy")
        align = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[t.get_horizontalalignment()]
        for i, line in enumerate(t.get_text().split("\n")):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.alignment = align
            para.line_spacing = getattr(t, "_linespacing", 1.2) / 1.2
            run = para.add_run()
            run.text = line
            set_font(run, size, col, bold)
    prs.save(out)
    return n_shapes, len(ax.texts), len(fig.axes) - 1


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, scale in [("poster_A1.pptx", 1.0), ("poster_A3.pptx", 0.5)]:
        n = build_pptx(scale, OUT / name)
        print("saved", OUT / name, "shapes, texts, charts:", n)


if __name__ == "__main__":
    main()

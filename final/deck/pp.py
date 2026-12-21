"""python-pptx 도우미: 중간발표와 같은 색·글꼴(나눔고딕 ExtraBold 제목 + 맑은 고딕 본문)과 로고."""
import copy, datetime as dt
from lxml import etree
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_TICK_LABEL_POSITION, XL_MARKER_STYLE
from pptx.oxml.ns import qn

H_FONT, B_FONT = "나눔고딕 ExtraBold", "맑은 고딕"
# 중간발표 색
D_BG, D_CARD, D_CARD2, D_TXT, D_MUTE, D_BLUE = "0F1420", "1A2132", "2A3348", "F3F4EF", "AAB2C0", "7FB0FF"
L_BG, L_CARD, L_INK, L_MUTE, L_LINE, BLUE = "F4F5F7", "FFFFFF", "111827", "4B5563", "D9DCE3", "2563EB"
ORANGE, PURPLE, GREEN, RED, GRAY, PALE = "F97316", "7C3AED", "16A34A", "DC2626", "8B93A1", "C3C8D2"
# 전략 색 (모든 차트 공통)
SC = {"봉인 규칙": ORANGE, "중간발표 규칙": BLUE, "엔진 없이": "A78BFA", "QQQ": GRAY, "균등": "4B5563", "워크포워드": ORANGE, "중간규칙 고정": BLUE}
SC_D = {**SC, "균등": "D1D5DB", "중간발표 규칙": D_BLUE, "중간규칙 고정": D_BLUE}

W, Hh = Inches(13.333), Inches(7.5)
LOGO = None

def rgb(h): return RGBColor.from_string(h)

def new():
    p = Presentation(); p.slide_width, p.slide_height = W, Hh; return p

def _font(run, name, size=None, bold=None, color=None, italic=None):
    f = run.font
    if size: f.size = Pt(size)
    if bold is not None: f.bold = bold
    if italic is not None: f.italic = italic
    if color: f.color.rgb = rgb(color)
    f.name = name
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rPr.find(qn(tag))
        if el is None: el = etree.SubElement(rPr, qn(tag))
        el.set("typeface", name)

def slide(prs, dark=False, logo=True):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid(); s.background.fill.fore_color.rgb = rgb(D_BG if dark else L_BG)
    if logo and LOGO:
        s.shapes.add_picture(LOGO, Inches(11.38), Inches(0.33), height=Inches(0.2)).name = "logo"
        text(s, "8조 뫼비우스", 11.92, 0.27, 1.1, 0.3, 10.5, D_TXT if dark else L_INK, font=H_FONT, name="logo-text")
        text(s, str(len(prs.slides)), 12.23, 7.0, 0.5, 0.3, 11, D_MUTE if dark else "9CA3AF", font=H_FONT, align="r", name="page")
    return s

def text(s, t, x, y, w, h, size=16, color=L_INK, font=B_FONT, bold=False, align="l", anchor="t", name=None, spacing=None, italic=False):
    """t: 문자열 또는 [[(문자열, {옵션})...] 문단...] 또는 ["문단", ...]"""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name: tb.name = name
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    paras = t if isinstance(t, list) else [t]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        if spacing: p.space_after = Pt(spacing)
        runs = para if isinstance(para, list) else [(para, {})]
        for rt, o in runs:
            r = p.add_run(); r.text = rt
            _font(r, o.get("font", font), o.get("size", size), o.get("bold", bold), o.get("color", color), o.get("italic", italic))
    return tb

def box(s, x, y, w, h, fill, line=None, radius=0.06, name=None, lw=1.0):
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if radius: shp.adjustments[0] = radius
    shp.fill.solid(); shp.fill.fore_color.rgb = rgb(fill)
    if line: shp.line.color.rgb = rgb(line); shp.line.width = Pt(lw)
    else: shp.line.fill.background()
    shp.shadow.inherit = False
    if name: shp.name = name
    return shp

def head(s, kicker, title, dark=False, size=30):
    text(s, kicker, 0.6, 0.62, 10, 0.3, 12.5, D_BLUE if dark else BLUE, font=H_FONT, name="kicker")
    text(s, title, 0.6, 0.92, 12.1, 0.9, size, D_TXT if dark else L_INK, font=H_FONT, name="title")

def foot(s, t, dark=False):
    text(s, t, 0.6, 7.02, 11.4, 0.3, 10.5, D_MUTE if dark else "6B7280", name="footnote")

def notes(s, t): s.notes_slide.notes_text_frame.text = t

def stat(s, x, y, w, big, label, sub=None, color=L_INK, dark=False, bigsize=40, card=True, h=None):
    h = h or (1.55 if sub else 1.3)
    if card: box(s, x, y, w, h, D_CARD if dark else L_CARD, None if dark else L_LINE)
    text(s, big, x + 0.25, y + 0.18, w - 0.4, 0.7, bigsize, color, font=H_FONT)
    text(s, label, x + 0.25, y + 0.18 + bigsize / 60, w - 0.4, 0.35, 14, D_TXT if dark else L_INK, bold=True)
    if sub: text(s, sub, x + 0.25, y + 0.55 + bigsize / 60, w - 0.4, 0.5, 12, D_MUTE if dark else L_MUTE)

# ---------- 차트 ----------
def _style_axes(ch, dark, size=12):
    col = D_MUTE if dark else L_MUTE
    ch.font.size = Pt(size); ch.font.color.rgb = rgb(col); ch.font.name = B_FONT

def _gridlines(axis, dark):
    axis.has_major_gridlines = True
    gl = axis.major_gridlines.format.line; gl.color.rgb = rgb("2A3348" if dark else "E5E7EB"); gl.width = Pt(0.75)

def _noline(axis):
    axis.format.line.fill.background()

def line_chart(s, x, y, w, h, cats, series, dark=False, log=False, fmt='0%', colors=None, widths=None, dash=None, legend=True, date_axis=False, ymin=None, ymax=None, major=None, smooth=False, label_last=False):
    if date_axis:
        return time_chart(s, x, y, w, h, cats, series, dark, log, fmt, colors, widths, dash, legend, ymin, ymax)
    cd = CategoryChartData(); cd.categories = cats
    for nm, vals in series: cd.add_series(nm, vals)
    gf = s.shapes.add_chart(XL_CHART_TYPE.LINE, Inches(x), Inches(y), Inches(w), Inches(h), cd); ch = gf.chart
    _style_axes(ch, dark)
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout = False; ch.legend.font.size = Pt(11)
        ch.legend.font.color.rgb = rgb(D_TXT if dark else L_INK)
    colors = colors or SC
    for i, ser in enumerate(ch.plots[0].series):
        nm = series[i][0]; ln = ser.format.line
        ln.color.rgb = rgb((colors.get(nm) if isinstance(colors, dict) else colors[i]) or GRAY)
        ln.width = Pt((widths or {}).get(nm, 2.0)); ser.smooth = smooth
        ser.marker.style = XL_MARKER_STYLE.NONE
        if dash and nm in dash:
            from pptx.enum.dml import MSO_LINE_DASH_STYLE
            ln.dash_style = MSO_LINE_DASH_STYLE.DASH
    va, ca = ch.value_axis, ch.category_axis
    _gridlines(va, dark); _noline(va); va.tick_labels.number_format = fmt; va.tick_labels.number_format_is_linked = False
    if ymin is not None: va.minimum_scale = ymin
    if ymax is not None: va.maximum_scale = ymax
    if major: va.major_unit = major
    ca.format.line.color.rgb = rgb("2A3348" if dark else L_LINE); ca.has_major_gridlines = False
    ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    if log:
        sc = va._element.find(qn("c:scaling"))
        lb = etree.SubElement(sc, qn("c:logBase")); lb.set("val", "10"); sc.remove(lb); sc.insert(0, lb)
    if date_axis:
        _skip(ca, 1)
    return ch

def _skip(ca, v):
    ax = ca._element
    for tag in ("c:tickLblSkip", "c:tickMarkSkip"):
        el = ax.find(qn(tag))
        if el is None:
            el = etree.SubElement(ax, qn(tag)); nm = ax.find(qn("c:noMultiLvlLbl"))
            if nm is not None: ax.remove(el); nm.addprevious(el)
        el.set("val", str(v if tag == "c:tickLblSkip" else 10000))

def _year_ticks(ca, cats):
    """날짜 문자열 범주: 해마다 한 번만 라벨이 보이도록 tickLblSkip/tickMarkSkip 설정."""
    n = len(cats); yrs = len(set(str(c)[:4] for c in cats)); per = max(1, round(n / max(yrs, 1)))
    step = per * (2 if yrs > 10 else 1)
    ax = ca._element
    for tag, v in (("c:tickLblSkip", step), ("c:tickMarkSkip", step)):
        el = ax.find(qn(tag))
        if el is None:
            el = etree.SubElement(ax, qn(tag))
            # 스키마 순서: noMultiLvlLbl 앞
            nm = ax.find(qn("c:noMultiLvlLbl"))
            if nm is not None: ax.remove(el); nm.addprevious(el)
        el.set("val", str(v))

def bar_chart(s, x, y, w, h, cats, series, dark=False, fmt='0%', colors=None, horizontal=False, labels=True, legend=None, gap=60, overlap=0, ymin=None, ymax=None, point_colors=None, label_size=12):
    cd = CategoryChartData(); cd.categories = cats
    for nm, vals in series: cd.add_series(nm, vals)
    t = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    ch = s.shapes.add_chart(t, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    _style_axes(ch, dark)
    legend = (len(series) > 1) if legend is None else legend
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout = False; ch.legend.font.size = Pt(11)
        ch.legend.font.color.rgb = rgb(D_TXT if dark else L_INK)
    pl = ch.plots[0]; pl.gap_width = gap; pl.overlap = overlap
    for i, ser in enumerate(pl.series):
        nm = series[i][0]
        ser.format.fill.solid(); ser.format.fill.fore_color.rgb = rgb((colors.get(nm) if isinstance(colors, dict) else colors[i]) if colors else BLUE)
        ser.invert_if_negative = False
        if point_colors and i in point_colors:
            for j, c in enumerate(point_colors[i]):
                pt = ser.points[j]; pt.format.fill.solid(); pt.format.fill.fore_color.rgb = rgb(c)
                dpt = ser._element.findall(qn("c:dPt"))[-1]
                if dpt.find(qn("c:invertIfNegative")) is None:
                    inv = etree.SubElement(dpt, qn("c:invertIfNegative")); inv.set("val", "0"); dpt.remove(inv); dpt.find(qn("c:idx")).addnext(inv)
    if labels:
        pl.has_data_labels = True; dl = pl.data_labels; dl.number_format = fmt; dl.number_format_is_linked = False
        dl.font.size = Pt(label_size); dl.font.bold = True; dl.font.color.rgb = rgb(D_TXT if dark else L_INK)
        from pptx.enum.chart import XL_LABEL_POSITION
        dl.position = XL_LABEL_POSITION.OUTSIDE_END
    va, ca = ch.value_axis, ch.category_axis
    va.visible = False; va.has_major_gridlines = False
    if ymin is not None: va.minimum_scale = ymin
    if ymax is not None: va.maximum_scale = ymax
    ca.format.line.color.rgb = rgb("2A3348" if dark else L_LINE); ca.tick_labels.font.size = Pt(12)
    ca.tick_labels.font.color.rgb = rgb(D_TXT if dark else L_INK)
    ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    if horizontal: ca.reverse_order = True
    return ch

def scatter(s, x, y, w, h, groups, dark=False, xfmt='0%', yfmt='0%', xmin=None, xmax=None, ymin=None, ymax=None, legend=True):
    """groups: [(이름, [(x,y)...], 색, 크기)]"""
    cd = XyChartData()
    for nm, pts, _, _ in groups:
        se = cd.add_series(nm)
        for a, b in pts: se.add_data_point(a, b)
    ch = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    _style_axes(ch, dark); ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout = False; ch.legend.font.size = Pt(11)
        ch.legend.font.color.rgb = rgb(D_TXT if dark else L_INK)
    for i, ser in enumerate(ch.plots[0].series):
        _, _, col, sz = groups[i]
        ser.format.line.fill.background()
        ser.marker.style = XL_MARKER_STYLE.CIRCLE; ser.marker.size = sz
        ser.marker.format.fill.solid(); ser.marker.format.fill.fore_color.rgb = rgb(col); ser.marker.format.line.fill.background()
    for ax, f, lo, hi in ((ch.value_axis, yfmt, ymin, ymax), (ch.category_axis, xfmt, xmin, xmax)):
        ax.tick_labels.number_format = f; ax.tick_labels.number_format_is_linked = False
        if lo is not None: ax.minimum_scale = lo
        if hi is not None: ax.maximum_scale = hi
        _gridlines(ax, dark); _noline(ax)
    return ch

def table(s, x, y, w, rows, colw=None, dark=False, size=12, rowh=0.36, hl_cols=None, hl_color=ORANGE, first_bold=True, header_fill=None):
    nr, nc = len(rows), len(rows[0])
    gt = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(rowh * nr)).table
    tblPr = gt._tbl.tblPr; tblPr.set("bandRow", "0"); tblPr.set("firstRow", "0")
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is not None: sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"   # 스타일 없음
    if colw:
        for i, cw in enumerate(colw): gt.columns[i].width = Inches(cw)
    for r in range(nr):
        gt.rows[r].height = Inches(rowh)
        for c in range(nc):
            cell = gt.cell(r, c); v = rows[r][c]
            cell.fill.solid(); cell.fill.fore_color.rgb = rgb(header_fill or (D_CARD2 if dark else "E9ECF2")) if r == 0 else rgb(D_CARD if dark else L_CARD)
            cell.margin_left = cell.margin_right = Inches(0.1); cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame; p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.RIGHT
            run = p.add_run(); run.text = str(v)
            col = D_TXT if dark else L_INK
            if hl_cols and c in hl_cols and r > 0: col = hl_color
            _font(run, B_FONT, size, bold=(r == 0) or (c == 0 and first_bold), color=col)
            _cell_border(cell, "2A3348" if dark else L_LINE)
    return gt

def _cell_border(cell, color):
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        ln = etree.SubElement(tcPr, qn(tag)); ln.set("w", "6350")
        if tag in ("a:lnL", "a:lnR"):
            etree.SubElement(ln, qn("a:noFill"))
        else:
            sf = etree.SubElement(ln, qn("a:solidFill")); c = etree.SubElement(sf, qn("a:srgbClr")); c.set("val", color)

def arrow(s, x1, y1, x2, y2, color, w=1.75):
    from pptx.enum.shapes import MSO_CONNECTOR
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color); c.line.width = Pt(w)
    ln = c.line._get_or_add_ln(); te = etree.SubElement(ln, qn("a:tailEnd")); te.set("type", "triangle")
    return c


def time_chart(s, x, y, w, h, dates, series, dark=False, log=False, fmt='0%', colors=None, widths=None, dash=None, legend=True, ymin=None, ymax=None):
    """날짜 → 소수 연도 x축(XY 산점도 + 선). 연도 눈금이 정확히 찍힌다."""
    import datetime as _dt, math
    from pptx.enum.dml import MSO_LINE_DASH_STYLE
    xs = []
    for d in dates:
        t = _dt.date.fromisoformat(str(d)[:10]); xs.append(t.year + (t.timetuple().tm_yday - 1) / 365.25)
    cd = XyChartData()
    for nm, vals in series:
        se = cd.add_series(nm)
        for a, b in zip(xs, vals):
            if b is not None and b == b: se.add_data_point(a, b)
    ch = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    _style_axes(ch, dark); ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout = False; ch.legend.font.size = Pt(11)
        ch.legend.font.color.rgb = rgb(D_TXT if dark else L_INK)
    colors = colors or SC
    for i, ser in enumerate(ch.plots[0].series):
        nm = series[i][0]; ln = ser.format.line
        ln.color.rgb = rgb((colors.get(nm) if isinstance(colors, dict) else colors[i]) or GRAY); ln.width = Pt((widths or {}).get(nm, 2.0))
        ser.marker.style = XL_MARKER_STYLE.NONE; ser.smooth = False
        if dash and nm in dash: ln.dash_style = MSO_LINE_DASH_STYLE.DASH
    va, xa = ch.value_axis, ch.category_axis
    _gridlines(va, dark); _noline(va); va.tick_labels.number_format = fmt; va.tick_labels.number_format_is_linked = False
    if ymin is not None: va.minimum_scale = ymin
    if ymax is not None: va.maximum_scale = ymax
    if log:
        sc = va._element.find(qn("c:scaling")); lb = etree.SubElement(sc, qn("c:logBase")); lb.set("val", "10"); sc.remove(lb); sc.insert(0, lb)
    xa.minimum_scale = math.floor(min(xs)); xa.maximum_scale = math.ceil(max(xs)); xa.major_unit = 1 if (max(xs) - min(xs)) < 10 else 2
    xa.tick_labels.number_format = '0'; xa.tick_labels.number_format_is_linked = False
    xa.has_major_gridlines = False; xa.format.line.color.rgb = rgb("2A3348" if dark else L_LINE)
    xa.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    return ch


def _manual_plot(ch, x, y, w, h):
    pa = ch._chartSpace.find(qn("c:chart")).find(qn("c:plotArea"))
    lay = pa.find(qn("c:layout"))
    if lay is None:
        lay = etree.SubElement(pa, qn("c:layout")); pa.remove(lay); pa.insert(0, lay)
    for c in list(lay): lay.remove(c)
    ml = etree.SubElement(lay, qn("c:manualLayout"))
    for tag, v in (("c:layoutTarget", "inner"), ("c:xMode", "edge"), ("c:yMode", "edge"), ("c:x", x), ("c:y", y), ("c:w", w), ("c:h", h)):
        e = etree.SubElement(ml, qn(tag)); e.set("val", str(v))

def range_xy(s, x, y, w, h, names, lo, mid, hi, colors, fmt='0%', xmin=None, xmax=None, dark=False, labfmt=None, major=None, namew=1.75):
    """가로 범위 막대: 왼쪽 이름·중앙값 열 + XY 굵은 선(5%~95%), 흰 점 = 중앙."""
    n = len(names); cd = XyChartData()
    for i in range(n):
        se = cd.add_series(names[i]); yy = n - i; se.add_data_point(lo[i], yy); se.add_data_point(hi[i], yy)
    md = cd.add_series("중앙")
    for i in range(n): md.add_data_point(mid[i], n - i)
    cx, cw = x + namew, w - namew
    ch = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, Inches(cx), Inches(y), Inches(cw), Inches(h), cd).chart
    _style_axes(ch, dark); ch.has_legend = False
    PY, PH = 0.03, 0.82; _manual_plot(ch, 0.03, PY, 0.94, PH)
    ser = list(ch.plots[0].series)
    for i in range(n):
        ln = ser[i].format.line; ln.color.rgb = rgb(colors[i]); ln.width = Pt(16); ser[i].smooth = False
        ser[i].marker.style = XL_MARKER_STYLE.NONE; ln._get_or_add_ln().set("cap", "rnd")
    m = ser[n]; m.format.line.fill.background(); m.marker.style = XL_MARKER_STYLE.CIRCLE; m.marker.size = 8
    m.marker.format.fill.solid(); m.marker.format.fill.fore_color.rgb = rgb("FFFFFF"); m.marker.format.line.color.rgb = rgb(L_INK); m.marker.format.line.width = Pt(1.25)
    vmin, vmax = 0.4, n + 0.6
    va, xa = ch.value_axis, ch.category_axis
    va.minimum_scale = vmin; va.maximum_scale = vmax; va.visible = False; va.has_major_gridlines = False
    xa.tick_labels.number_format = fmt; xa.tick_labels.number_format_is_linked = False
    if xmin is not None: xa.minimum_scale = xmin
    if xmax is not None: xa.maximum_scale = xmax
    if major: xa.major_unit = major
    _gridlines(xa, dark); xa.format.line.fill.background()
    lf = labfmt or (lambda v: f"{v * 100:.0f}%")
    for i in range(n):
        yy = n - i; ty = y + h * (PY + PH * (vmax - yy) / (vmax - vmin))
        text(s, [[(names[i], {"bold": True, "color": D_TXT if dark else L_INK})], [("중앙 " + lf(mid[i]), {"color": colors[i] if colors[i] not in (PALE,) else L_MUTE, "bold": True, "size": 12})]],
             x, ty - 0.27, namew - 0.1, 0.55, 13, L_INK, align="r", anchor="m")
    return ch

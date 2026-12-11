"""The schemes of docs/GUIDE.pdf as inline SVG. Used by scripts/build_guide.py."""

from __future__ import annotations

import html

INK, MUTED, LINE = "#20201e", "#5c5b56", "#8a8984"
BLUE_F, BLUE_S = "#e3eefb", "#2a78d6"
ORANGE_F, ORANGE_S = "#fdebe1", "#eb6834"
AQUA_F, AQUA_S = "#def4ea", "#12936a"
GREY_F, GREY_S = "#f1f0ec", "#8a8984"
KINDS = {"blue": (BLUE_F, BLUE_S), "orange": (ORANGE_F, ORANGE_S), "aqua": (AQUA_F, AQUA_S), "grey": (GREY_F, GREY_S)}


def svg(width, height, body):
    return (f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial">'
            '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto"><path d="M0 0L10 5L0 10z" fill="{LINE}"/></marker></defs>{body}</svg>')


def text(x, y, s, size=12.5, bold=False, color=INK, anchor="middle"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}"'
            f'{" font-weight=\"600\"" if bold else ""}>{html.escape(s)}</text>')


def box(x, y, w, h, title, lines=(), kind="blue", size=12.5):
    fill, stroke = KINDS[kind]
    out = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>'
    step = size + 3
    top = y + (h - (len(lines) * step + size)) / 2 + size - 1
    out += text(x + w / 2, top, title, size, bold=True)
    for i, ln in enumerate(lines):
        out += text(x + w / 2, top + (i + 1) * step, ln, size - 1.5, color=MUTED)
    return out


def arrow(x1, y1, x2, y2, dashed=False):
    d = ' stroke-dasharray="4 3"' if dashed else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{LINE}" stroke-width="1.6" marker-end="url(#a)"{d}/>'


def pipeline():
    b = ""
    b += box(0, 0, 215, 74, "1. Land ads", ["300 read and typed by hand:", "price, area, zoning, pin"], "orange")
    b += box(232, 0, 215, 74, "2. OpenStreetMap", ["roads, bus stops, schools,", "parks, coast, hotels"], "aqua")
    b += box(464, 0, 216, 74, "3. Satellite and terrain", ["night lights, vegetation,", "radar, height, built-up"], "aqua")
    for x in (107, 340, 572):
        b += arrow(x, 76, 340 + (x - 340) * 0.45, 112)
    b += box(150, 114, 380, 58, "4. One table: 300 rows × 40 features",
             ["each row = one ad + what surrounds its pin (a feature vector)"])
    b += arrow(340, 174, 340, 196)
    b += box(150, 198, 380, 58, "5. Train and test five models",
             ["spatial block cross-validation, nested tuning"])
    b += arrow(340, 258, 340, 280)
    b += box(150, 282, 380, 58, "6. Keep the most accurate: LightGBM", ["750 small decision trees added together"])
    b += arrow(240, 342, 120, 370) + arrow(340, 342, 340, 370) + arrow(440, 342, 560, 370)
    b += box(0, 372, 215, 62, "7a. Explain", ["SHAP: which features", "moved each value"], "grey")
    b += box(232, 372, 215, 62, "7b. Value map", ["230,181 cells of 100 m"], "grey")
    b += box(464, 372, 216, 62, "7c. Web application", ["click, search, scenarios,", "price index, retrain"], "grey")
    return svg(680, 436, b)


def buffer():
    b = ""
    # raster pixels under the buffer
    for i in range(14):
        for j in range(14):
            cx, cy = 60 + i * 15, 35 + j * 15
            inside = (cx + 7.5 - 165) ** 2 + (cy + 7.5 - 140) ** 2 <= 92 ** 2
            fill = "#9ec5f4" if inside else "#f1f0ec"
            b += f'<rect x="{cx}" y="{cy}" width="15" height="15" fill="{fill}" stroke="#ffffff"/>'
    b += f'<circle cx="165" cy="140" r="92" fill="none" stroke="{BLUE_S}" stroke-width="2"/>'
    b += f'<circle cx="165" cy="140" r="6" fill="{ORANGE_S}" stroke="#fff" stroke-width="2"/>'
    b += f'<line x1="165" y1="140" x2="257" y2="140" stroke="{INK}" stroke-width="1.2"/>' + text(212, 134, "250 m", 11)
    b += text(165, 268, "Raster feature: mean of the pixels in the circle", 12, bold=True)
    b += text(165, 285, "(a zonal statistic over a buffer)", 11, color=MUTED)
    # vector distances
    px, py = 500, 140
    b += f'<path d="M370 232 C430 205 520 245 670 215" fill="none" stroke="#1c5cab" stroke-width="3"/>'
    b += text(655, 238, "sea coast", 11, color="#1c5cab", anchor="end")
    b += f'<path d="M370 40 L670 78" fill="none" stroke="{INK}" stroke-width="3"/>' + text(385, 30, "main road", 11, anchor="start")
    b += f'<rect x="610" y="124" width="14" height="14" fill="{AQUA_S}"/>' + text(617, 156, "nearest school", 11)
    b += f'<circle cx="400" cy="130" r="7" fill="{ORANGE_S}"/>' + text(400, 154, "bus stop", 11)
    for x2, y2 in ((493, 221), (511, 58), (610, 131), (408, 130)):
        b += arrow(px, py, x2, y2, dashed=True)
    b += f'<circle cx="{px}" cy="{py}" r="6" fill="{ORANGE_S}" stroke="#fff" stroke-width="2"/>'
    b += text(522, 124, "the parcel", 11, anchor="start")
    b += text(520, 268, "Vector feature: straight-line distance in metres", 12, bold=True)
    b += text(520, 285, "(nearest-neighbour proximity analysis)", 11, color=MUTED)
    return svg(680, 295, b)


def supervised():
    b = text(0, 14, "A. Training (done once, on ads whose price we know)", 13, bold=True, anchor="start")
    b += box(0, 26, 190, 62, "Features X", ["40 facts about each parcel"], "aqua")
    b += box(0, 100, 190, 62, "Label y", ["ln(asking TL/m²)"], "orange")
    b += arrow(192, 57, 252, 85) + arrow(192, 131, 252, 103)
    b += box(254, 63, 180, 62, "Learning algorithm", ["finds rules linking X to y"])
    b += arrow(436, 94, 494, 94)
    b += box(496, 63, 184, 62, "Model f", ["the saved rules"])
    b += text(0, 197, "B. Prediction (any point, with or without an ad)", 13, bold=True, anchor="start")
    b += box(0, 209, 190, 62, "Features of a new point", ["computed the same way"], "aqua")
    b += arrow(192, 240, 252, 240)
    b += box(254, 209, 180, 62, "Model f", ["no price given to it"])
    b += arrow(436, 240, 494, 240)
    b += box(496, 209, 184, 62, "Estimate ŷ = f(X)", ["value in TL/m² with a range"], "orange")
    return svg(680, 276, b)


def tree(node, names):
    def fmt(n):
        if n["feature"].startswith("dist"):
            return f"{names[n['feature']]} ≤ {n['threshold'] / 1000:.1f} km ?"
        return f"{names[n['feature']]} ≤ {n['threshold']:.1f} ?"

    def leaf(x, y, n):
        return box(x, y, 150, 52, f"{n['tl']:,.0f} TL/m²", [f"{n['n']} listings"], "orange")

    left, right = node["left"], node["right"]
    b = box(225, 0, 230, 52, fmt(node), [f"all {node['n']} listings, typical {node['tl']:,.0f} TL/m²"])
    b += arrow(280, 54, 185, 98) + arrow(400, 54, 495, 98)
    b += text(212, 74, "yes", 12, bold=True) + text(468, 74, "no", 12, bold=True)
    for x, n in ((70, left), (380, right)):
        b += box(x, 100, 230, 52, fmt(n), [f"{n['n']} listings"])
    for x0, n in ((70, left), (380, right)):
        b += arrow(x0 + 60, 154, x0 + 15, 196) + arrow(x0 + 170, 154, x0 + 215, 196)
        b += text(x0 + 22, 174, "yes", 11) + text(x0 + 208, 174, "no", 11)
    b += leaf(0, 198, left["left"]) + leaf(170, 198, left["right"]) + leaf(360, 198, right["left"])
    b += leaf(530, 198, right["right"])
    return svg(680, 252, b)


def mini_tree(x, y, kind="blue"):
    fill, stroke = KINDS[kind]
    out = ""
    for x2, y2 in ((x - 18, y + 24), (x + 18, y + 24)):
        out += f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{stroke}"/>'
        for dx in (-9, 9):
            out += f'<line x1="{x2}" y1="{y2}" x2="{x2 + dx}" y2="{y2 + 20}" stroke="{stroke}"/>'
            out += f'<circle cx="{x2 + dx}" cy="{y2 + 20}" r="4" fill="{fill}" stroke="{stroke}"/>'
        out += f'<circle cx="{x2}" cy="{y2}" r="5" fill="{fill}" stroke="{stroke}"/>'
    return out + f'<circle cx="{x}" cy="{y}" r="6" fill="{fill}" stroke="{stroke}"/>'


def bagging_boosting():
    b = text(0, 14, "Bagging (Random Forest): independent trees, then an average", 13, bold=True, anchor="start")
    b += box(0, 52, 110, 52, "Training data", kind="grey")
    for i, x in enumerate((220, 340, 460)):
        b += arrow(112, 78, x - 40, 38 + 8 * i, dashed=True) + mini_tree(x, 40)
        b += text(x, 108, f"random sample {i + 1}", 10.5, color=MUTED) + arrow(x, 114, 560, 142)
    b += text(520, 70, "… 500 trees", 12, color=MUTED, anchor="start")
    b += box(500, 144, 180, 40, "average of all trees", kind="orange")
    b += text(0, 225, "Boosting (XGBoost, LightGBM): each tree repairs what is still wrong", 13, bold=True, anchor="start")
    xs = (60, 250, 440)
    for i, x in enumerate(xs):
        b += mini_tree(x, 250, "aqua")
        b += text(x, 316, ("tree 1: learns the price", "tree 2: learns the errors", "tree 3: learns what is left")[i], 11,
                  color=MUTED)
    for x in xs[:-1]:
        b += arrow(x + 45, 265, x + 145, 265) + text(x + 95, 255, "errors", 10.5, color=MUTED)
    b += arrow(485, 265, 545, 265) + text(560, 269, "… 750 trees", 12, color=MUTED, anchor="start")
    b += box(190, 335, 300, 40, "sum of all trees, each shrunk by the learning rate", kind="orange", size=12)
    return svg(680, 378, b)


def growth():
    def node(x, y, split):
        fill, stroke = KINDS["blue" if split else "orange"]
        return f'<circle cx="{x}" cy="{y}" r="9" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'

    def edge(a, c):
        return f'<line x1="{a[0]}" y1="{a[1]}" x2="{c[0]}" y2="{c[1]}" stroke="{LINE}"/>'

    b = text(160, 14, "Level-wise (XGBoost's default)", 13, bold=True)
    root, l1 = (160, 40), [(90, 90), (230, 90)]
    l2 = [(55, 140), (125, 140), (195, 140), (265, 140)]
    for i, p in enumerate(l1):
        b += edge(root, p) + edge(p, l2[2 * i]) + edge(p, l2[2 * i + 1])
    b += node(*root, True) + "".join(node(*p, True) for p in l1) + "".join(node(*p, False) for p in l2)
    b += text(160, 175, "splits a whole level at a time: a balanced tree", 11.5, color=MUTED)
    b += text(520, 14, "Leaf-wise (LightGBM)", 13, bold=True)
    r, a, c = (520, 40), (450, 90), (590, 90)
    d, e = (550, 140), (630, 140)
    f, g = (515, 190), (585, 190)
    for p, q in ((r, a), (r, c), (c, d), (c, e), (d, f), (d, g)):
        b += edge(p, q)
    b += node(*r, True) + node(*c, True) + node(*d, True) + "".join(node(*p, False) for p in (a, e, f, g))
    b += text(520, 220, "splits the one leaf that cuts the error most: a lopsided tree", 11.5, color=MUTED)
    return svg(680, 228, b)


def nested_cv():
    b = text(0, 14, "Outer loop: measures accuracy (5 folds of 2 km blocks)", 13, bold=True, anchor="start")
    for r in range(5):
        y = 24 + r * 24
        b += text(0, y + 14, f"Round {r + 1}", 11.5, anchor="start")
        for c in range(5):
            test = r == c
            fill, stroke = KINDS["orange" if test else "blue"]
            b += f'<rect x="{62 + c * 84}" y="{y}" width="80" height="19" rx="3" fill="{fill}" stroke="{stroke}"/>'
            b += text(102 + c * 84, y + 14, "test" if test else "train", 11)
    b += arrow(520, 134, 520, 190) + text(510, 164, "inside the training part only", 11.5, color=MUTED, anchor="end")
    b += text(0, 186, "Inner loop: chooses the settings (3 folds, 25 random combinations)", 13, bold=True, anchor="start")
    for r in range(3):
        y = 196 + r * 24
        b += text(0, y + 14, f"Fold {r + 1}", 11.5, anchor="start")
        for c in range(3):
            fill, stroke = KINDS["aqua" if r == c else "blue"]
            b += f'<rect x="{62 + c * 112}" y="{y}" width="108" height="19" rx="3" fill="{fill}" stroke="{stroke}"/>'
            b += text(116 + c * 112, y + 14, "validate" if r == c else "fit", 11)
    b += box(430, 196, 250, 67, "Best combination", ["refitted on the whole outer training", "part, then scored on the test part"],
             "orange")
    b += arrow(400, 230, 428, 230)
    return svg(680, 268, b)


def retrain():
    b = box(0, 0, 150, 66, "Upload", ["new ads or new", "map features"], "orange")
    b += box(176, 0, 150, 66, "Check each row", ["refuse bad rows", "with a reason"], "grey")
    b += box(352, 0, 150, 66, "Refit 3 times", ["three random seeds,", "before and after"])
    b += box(528, 0, 152, 66, "Compare", ["accuracy, value map,", "change map"], "aqua")
    for x in (152, 328, 504):
        b += arrow(x, 33, x + 22, 33)
    return svg(680, 70, b)

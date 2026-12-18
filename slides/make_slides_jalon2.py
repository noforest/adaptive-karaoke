"""Génère slides/jalon2.pptx, la suite des 6 slides du jalon 1 (numérotées à partir de 7).

Lancer depuis la racine du repo : python slides/make_slides_jalon2.py
- masque, titre, trait et numéro repris de presentation_langchain(3).pptx (lu seulement)
- seulement des formes simples (rectangles, ovales, traits, flèches) et du texte : tout reste
  éditable dans LibreOffice Impress et Google Slides, aucune image ni graphique embarqué
- les figures (spectro, frise des clips, barres, splits) sont lues dans toydata/
- pas de point-virgule, pas de point comme séparateur (vérifié par check())
"""
import copy
import csv
import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from const import PHONES, BRAZIER_2021, PARK_2024  # noqa: E402

REF = Path.home() / "Downloads" / "presentation_langchain(3).pptx"
OUT = REPO / "slides" / "jalon2.pptx"
TOY = REPO / "toydata"
FIRST_NUM = 7  # le jalon 1 s'arrête à 6

NAVY = RGBColor(0x1F, 0x3A, 0x5F)
GRAY = RGBColor(0x59, 0x59, 0x59)
LGRAY = RGBColor(0xA6, 0xA6, 0xA6)
PALE = RGBColor(0xEE, 0xF1, 0xF5)
TEXT = RGBColor(0x20, 0x20, 0x20)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x38, 0x76, 0x1D)
ORANGE = RGBColor(0xE6, 0x91, 0x38)
RED = RGBColor(0xC0, 0x39, 0x2B)
FONT = "Arial"
LW = 1.25

# ---------------------------------------------------------------- base : la référence sans ses slides
prs = Presentation(str(REF))
_ref = list(prs.slides)
BLANK = _ref[1].slide_layout


def _find(slide, name_end):
    return copy.deepcopy(next(sh for sh in slide.shapes if sh.name.endswith(name_end))._element)


TPL_TITLE, TPL_LINE, TPL_NUM = (_find(_ref[1], n) for n in (";92;p14", ";93;p14", ";94;p14"))
for sld_id in list(prs.slides._sldIdLst):
    prs.part.drop_rel(sld_id.rId)
    prs.slides._sldIdLst.remove(sld_id)


# ---------------------------------------------------------------- helpers (repris de make_slides.py)
def clone(slide, el):
    el = copy.deepcopy(el)
    tree = slide.shapes._spTree
    ids = [int(x) for x in tree.xpath("//p:cNvPr/@id")] or [1]
    el.xpath("./*[1]/p:cNvPr")[0].set("id", str(max(ids) + 1))
    tree.append(el)
    return slide.shapes[-1]


def set_text(sh, txt):
    first = sh.text_frame.paragraphs[0]
    for r in first.runs[1:]:
        r._r.getparent().remove(r._r)
    first.runs[0].text = txt


def new_slide(title):
    s = prs.slides.add_slide(BLANK)
    set_text(clone(s, TPL_TITLE), title)
    clone(s, TPL_LINE)
    set_text(clone(s, TPL_NUM), str(FIRST_NUM + len(prs.slides) - 1))
    return s


def _fill(tf, paras, size, col, bold, italic, align, space):
    """paras : liste de str, ou de listes de runs (texte, options)."""
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if i and space:
            p.space_before = Pt(space)
        for txt, o in ([(para, {})] if isinstance(para, str) else para):
            r = p.add_run()
            r.text = txt
            f = r.font
            f.name, f.size = FONT, Pt(o.get("size", size))
            f.bold, f.italic = o.get("bold", bold), o.get("italic", italic)
            f.color.rgb = o.get("col", col)


def text(s, x, y, w, h, paras, size=14, col=TEXT, bold=False, italic=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, space=6):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.05)
    _fill(tf, paras, size, col, bold, italic, align, space)
    return tb


def bullets(s, x, y, w, h, items, size=14, space=8, col=TEXT):
    return text(s, x, y, w, h, [f"- {it}" if isinstance(it, str) else [("- ", {})] + it for it in items],
                size=size, space=space, col=col)


def _plain(sh):
    sh.shadow.inherit = False
    for ref in sh._element.xpath(".//a:effectRef"):
        ref.set("idx", "0")


def box(s, x, y, w, h, txt=None, fill=WHITE, line=NAVY, size=12, col=TEXT, bold=False, italic=False,
        shape=MSO_SHAPE.RECTANGLE, align=PP_ALIGN.CENTER, dash=False, lw=LW, anchor=MSO_ANCHOR.MIDDLE,
        margin=0.05):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    _plain(sh)
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(lw)
        if dash:
            sh.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(margin)
    if txt is not None:
        _fill(tf, txt if isinstance(txt, list) else [txt], size, col, bold, italic, align, 0)
    return sh


def line(s, x1, y1, x2, y2, col=NAVY, lw=1.5, dash=False, arrow=False):
    """Trait, avec une pointe en (x2, y2) si arrow. Google dessine mal les flèches de moins de 0,3 in."""
    if arrow:
        assert math.hypot(x2 - x1, y2 - y1) >= 0.3 - 1e-6, "flèche trop courte pour Google Slides"
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = col
    c.line.width = Pt(lw)
    if dash:
        c.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    _plain(c)
    if arrow:
        ln = c.line._get_or_add_ln()
        ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    return c


def arrow(s, x1, y1, x2, y2, **kw):
    return line(s, x1, y1, x2, y2, arrow=True, **kw)


def mix(c1, c2, t):
    """Couleur entre c1 (t=0) et c2 (t=1)."""
    return RGBColor(*(round(a + (b - a) * t) for a, b in zip(c1, c2)))


# ---------------------------------------------------------------- données du toy dataset
SONG = "74f48bb018a341a1a3bfa285af808d5b"  # en-us, intro instrumentale puis paroles dès 33 s
WORDS = json.load(open(TOY / "phones" / f"{SONG}.json"))["words"]
ROWS = list(csv.DictReader(open(TOY / "clips" / "brazier" / "index.csv", encoding="utf-8")))


def song_langs():
    return {r["song"]: r["lang"] for r in ROWS}


def unknown_share():
    """% de phonèmes hors inventaire par langue, sur les json du toy."""
    unk, tot = {}, {}
    for f in (TOY / "phones").glob("*.json"):
        d = json.load(open(f))
        for w in d["words"]:
            for p in w["phones"]:
                tot[d["lang"]] = tot.get(d["lang"], 0) + 1
                unk[d["lang"]] = unk.get(d["lang"], 0) + (p not in PHONES)
    return {lang: 100 * unk[lang] / tot[lang] for lang in tot}


def toy_split():
    """Même tirage que split.py (graine 0, 5 % par langue), sans rien écrire dans toydata/."""
    sys.path.insert(0, str(REPO / "src" / "preprocessing"))
    import contextlib
    import io
    from split import split_songs
    with contextlib.redirect_stdout(io.StringIO()):
        return split_songs(ROWS, 0.05, random.Random(0))


def fr(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


# ---------------------------------------------------------------- slides
def s_status():
    s = new_slide("Depuis le jalon 1 : où on en est")
    steps = [("DALI", GREEN), ("Phonèmes", GREEN), ("Spectros", GREEN), ("Clips 30 s", GREEN),
             ("Splits", GREEN), ("CRNN causal", GREEN), ("Entraîner", ORANGE), ("DTW", LGRAY),
             ("Évaluer", LGRAY)]
    x, y, w, h, gap = 0.41, 1.45, 0.78, 0.75, 0.27
    for i, (name, col) in enumerate(steps):
        bx = x + i * (w + gap)
        box(s, bx, y, w, h, name, fill=col if col != LGRAY else WHITE, line=col, size=9,
            col=WHITE if col != LGRAY else GRAY, bold=True)
        if i < len(steps) - 1:
            arrow(s, bx + w - 0.02, y + h / 2, bx + w + gap + 0.02, y + h / 2, col=GRAY, lw=1.25)
    # accolades simples : prétraitement hors ligne / modèle / inférence
    for x0, x1, label in [(0, 4, "prétraitement hors ligne"), (5, 6, "modèle"), (7, 8, "inférence")]:
        a, b = x + x0 * (w + gap), x + x1 * (w + gap) + w
        line(s, a, y + h + 0.15, b, y + h + 0.15, col=GRAY, lw=1)
        text(s, a, y + h + 0.18, b - a, 0.3, [label], size=10, col=GRAY, italic=True, align=PP_ALIGN.CENTER)
    for i, (col, label) in enumerate([(GREEN, "fait"), (ORANGE, "en cours"), (LGRAY, "à venir")]):
        box(s, 0.5 + i * 1.5, 2.95, 0.22, 0.22, None, fill=col if col != LGRAY else WHITE, line=col)
        text(s, 0.75 + i * 1.5, 2.9, 1.1, 0.3, [label], size=11, col=GRAY)
    bullets(s, 0.5, 3.45, 9.0, 1.6, [
        "Les consignes du prof ont changé le prétraitement (slide suivante)",
        "Phonèmes et spectros calculés sur tout DALI : 6168 chansons (deepeirb)",
        "Le même code tourne sur un toy dataset de 50 chansons (sas) : toutes les figures en viennent",
        "Entraînement en cours sur deepeirb",
    ], size=14, space=7)


def s_answers():
    s = new_slide("Ce qui a changé depuis le jalon 1")
    text(s, 0.5, 1.1, 3.6, 0.3, ["Jalon 1 : plan ou question"], size=13, bold=True, col=GRAY)
    text(s, 5.4, 1.1, 4.1, 0.3, ["Décision"], size=13, bold=True, col=NAVY)
    rows = [
        ("Voix séparée avant le modèle", "Entraîner sur le mix, pas de séparation"),
        ("Spectros calculés à la volée", "Tout calculé hors ligne, le DataLoader ne fait que np.load"),
        ("Phonèmes mot par mot", "Phonèmes par ligne, pour garder les liaisons"),
        ("72 classes (phonèmes, ␣, inconnu, blank)", "+ 1 classe instrumental, cible des clips sans paroles"),
        ("Combien de frames futures ?", "Aucune : convolutions causales et LSTM dans un seul sens"),
    ]
    for i, (old, new) in enumerate(rows):
        y = 1.5 + i * 0.7
        box(s, 0.5, y, 3.9, 0.52, old, line=LGRAY, col=GRAY, size=12)
        arrow(s, 4.5, y + 0.26, 5.3, y + 0.26, col=NAVY)
        box(s, 5.4, y, 4.1, 0.52, new, fill=PALE, line=NAVY, col=NAVY, size=12, bold=True)


def s_dali():
    s = new_slide("DALI : 6 langues gardées")
    bullets(s, 0.5, 1.15, 4.2, 2.4, [
        "6168 chansons de DALI téléchargées et phonémisées",
        "Phonèmes hors inventaire de jhuang448 -> classe inconnu",
        "nl et pl : trop d'inconnus pour ~2 % des données -> écartés",
        "Gardées : en, fr, de, it, es, sv",
    ], size=14, space=9)
    box(s, 0.5, 3.85, 4.2, 0.9, [[("137 chansons", {"bold": True}), (" retirées sur 6168", {})],
                                 [("toy dataset : 50 chansons sur ces 6 langues", {"size": 11, "col": GRAY})]],
        fill=PALE, line=None, size=14, col=NAVY)
    # barres : % d'inconnus
    unk = unknown_share()
    bars = [(lang.split("-")[0], unk[lang], NAVY) for lang in ("en-us", "fr-fr", "de", "it", "es", "sv")]
    bars += [("nl", 14.7, RED), ("pl", 11.1, RED)]  # bilan sur tout DALI (README)
    x0, base, top, vmax, bw, gap = 5.3, 4.6, 1.5, 16, 0.38, 0.13
    text(s, x0 - 0.1, 1.1, 4.3, 0.3, ["% de phonèmes inconnus par langue"], size=12, bold=True, col=NAVY)
    line(s, x0, base, x0 + len(bars) * (bw + gap), base, col=GRAY, lw=1)
    for i, (lang, v, col) in enumerate(bars):
        bx = x0 + gap / 2 + i * (bw + gap)
        hgt = (base - top) * v / vmax
        box(s, bx, base - hgt, bw, hgt, None, fill=col, line=None)
        text(s, bx - 0.15, base - hgt - 0.28, bw + 0.3, 0.26, [fr(v)], size=10, col=col, align=PP_ALIGN.CENTER)
        text(s, bx - 0.15, base + 0.03, bw + 0.3, 0.26, [lang], size=11, col=TEXT, align=PP_ALIGN.CENTER)
    text(s, x0 - 0.1, 4.95, 4.4, 0.3, ["bleu : toy dataset, rouge : bilan sur tout DALI"], size=10, col=GRAY,
         italic=True)


def s_phonemes():
    s = new_slide("Phonèmes : par ligne, pour garder les liaisons")
    d = json.load(open(TOY / "phones" / "48a8bbfe7903401bb486808189c907d6.json"))  # la chanson fr du toy
    w = {x["text"]: x for x in d["words"][:3]}
    mes, absences = w["mes"], w["absences,"]
    # mot par mot
    text(s, 0.5, 1.15, 4.3, 0.3, ["Mot par mot"], size=13, bold=True, col=GRAY)
    for i, (word, ph) in enumerate([("mes", "m e"), ("absences", "a b s ɑ̃ s")]):
        box(s, 0.5 + i * 2.15, 1.55, 1.95, 0.45, f"« {word} »", line=LGRAY, col=GRAY)
        arrow(s, 1.475 + i * 2.15, 2.0, 1.475 + i * 2.15, 2.4, col=LGRAY)
        box(s, 0.5 + i * 2.15, 2.4, 1.95, 0.45, ph, line=LGRAY, col=GRAY, size=14)
    text(s, 0.5, 2.95, 4.1, 0.3, ["le z de la liaison est perdu"], size=11, col=RED, italic=True)
    # par ligne
    text(s, 5.2, 1.15, 4.3, 0.3, ["Par ligne (espeak)"], size=13, bold=True, col=NAVY)
    box(s, 5.2, 1.55, 4.3, 0.45, "« dans mes absences parfois »", fill=PALE, line=NAVY, col=NAVY)
    arrow(s, 7.35, 2.0, 7.35, 2.4)
    box(s, 5.2, 2.4, 4.3, 0.45, [[("d ɑ̃ | m e ", {}), ("z", {"bold": True, "col": GREEN}),
                                   (" | a b s ɑ̃ s | p a ʁ f w a", {})]], fill=PALE, line=NAVY, col=NAVY,
        size=14)
    text(s, 5.2, 2.95, 4.3, 0.3, ["le séparateur | redonne chaque mot"], size=11, col=GREEN, italic=True)
    # sortie : phones/<id>.json, mot + timestamps + phonèmes
    text(s, 0.5, 3.4, 9.0, 0.3, ["Sortie : un json par chanson, chaque mot garde son timestamp DALI"],
         size=13, bold=True, col=NAVY)
    for i, x in enumerate([mes, absences]):
        bx = 0.5 + i * 3.1
        box(s, bx, 3.8, 2.9, 0.75, [[(x["text"].strip(","), {"bold": True})],
                                    [(f"{fr(x['start'], 2)} s -> {fr(x['end'], 2)} s", {"size": 10, "col": GRAY})],
                                    [(" ".join(x["phones"]), {})]], line=NAVY, size=12, col=NAVY)
    bullets(s, 6.85, 3.75, 2.75, 1.3, ["Si espeak ne rend pas le même nombre de mots (« 1984 ») : ligne refaite "
                                       "mot par mot"], size=11, col=GRAY)


def s_classes():
    s = new_slide("La sortie du modèle : 73 classes")
    cols, cw, ch, x0, y0 = 18, 0.47, 0.36, 0.5, 1.2
    for i, p in enumerate(PHONES[:69]):
        r, c = divmod(i, cols)
        box(s, x0 + c * (cw + 0.04), y0 + r * (ch + 0.05), cw, ch, p, fill=PALE, line=None, size=11, col=NAVY)
    text(s, x0, y0 + 4 * (ch + 0.05) + 0.02, 6, 0.3, ["69 phonèmes de jhuang448 (ids 0 à 68)"], size=11,
         col=GRAY, italic=True)
    specials = [("69", "␣", "entre deux mots", NAVY), ("70", "inconnu", "hors inventaire", NAVY),
                ("71", "blank", "rien de neuf (CTC)", NAVY), ("72", "instru", "clip sans paroles", ORANGE)]
    for i, (idx, label, sub, col) in enumerate(specials):
        bx = 0.5 + i * 2.3
        box(s, bx, 3.3, 2.1, 0.6, [[(label, {"bold": True, "size": 15})]], fill=col, line=None, col=WHITE)
        text(s, bx, 3.92, 2.1, 0.5, [f"id {idx}", [(sub, {"col": GRAY, "size": 11})]], size=11,
             align=PP_ALIGN.CENTER, space=0)
    text(s, 6.9, 4.45, 2.6, 0.3, ["nouveau, consigne du prof"], size=11, col=ORANGE, italic=True,
         align=PP_ALIGN.CENTER)
    bullets(s, 0.5, 4.45, 6.2, 0.7, ["Mêmes ids que jhuang448 : leur modèle reste comparable (distillation)"],
            size=13)


def s_spectro():
    s = new_slide("Spectrogrammes : un dossier par jeu de paramètres")
    # vrai spectro du toy : « enola gay », dans le clip qui commence à 30 s
    S = np.load(TOY / "spectro" / "brazier" / f"{SONG}.npy").astype(np.float32)
    t0, t1 = 33.0, 35.4  # secondes, hop 10 ms
    patch = S[:, int(t0 * 100):int(t1 * 100)]
    nr, nc = 20, 48  # 20 x 48 rectangles (moyennes de 4 bandes mel x 5 frames)
    patch = patch[:nr * 4, :nc * 5].reshape(nr, 4, nc, 5).mean(axis=(1, 3))
    lo, hi = np.percentile(patch, 35), patch.max()  # contraste : le fond du mix passe en blanc
    gx, gy, cw, chh = 0.5, 1.25, 0.095, 0.11
    for r in range(nr):
        for c in range(nc):
            v = float(np.clip((patch[nr - 1 - r, c] - lo) / (hi - lo), 0, 1))  # graves en bas
            box(s, gx + c * cw, gy + r * chh, cw, chh, None, fill=mix(WHITE, NAVY, v), line=None)
    gw, gh = nc * cw, nr * chh
    line(s, gx, gy + gh + 0.05, gx + gw, gy + gh + 0.05, col=GRAY, lw=1)
    for wd in WORDS[:2]:
        a = gx + (wd["start"] - t0) / (t1 - t0) * gw
        b = gx + (min(wd["end"], t1) - t0) / (t1 - t0) * gw
        box(s, a, gy + gh + 0.12, b - a, 0.28, wd["text"], fill=PALE, line=None, size=11, col=NAVY, bold=True)
    text(s, gx, gy + gh + 0.45, gw, 0.3, [f"toy dataset, {fr(t0)} à {fr(t1)} s, mel en dB (temps ->, graves en bas)"],
         size=10, col=GRAY, italic=True)
    # les deux presets
    x = 5.35
    text(s, x, 1.15, 4.2, 0.3, ["Deux presets, deux dossiers"], size=13, bold=True, col=NAVY)
    for i, (name, p, ref) in enumerate([("brazier", BRAZIER_2021, "Brazier et Widmer 2021"),
                                        ("park", PARK_2024, "Park et al 2024")]):
        bx = x + i * 2.15
        hop_ms = 1000 * p["hop"] / p["sr"]
        box(s, bx, 1.55, 2.0, 1.75, [[(f"spectro/{name}/", {"bold": True})],
                                     [(f"{p['sr'] // 1000} kHz", {})], [(f"n_fft {p['fft']}", {})],
                                     [(f"hop {p['hop']} = {fr(hop_ms, 0)} ms", {})], [(f"{p['bin']} mels", {})],
                                     [(ref, {"size": 9, "col": GRAY, "italic": True})]],
            line=NAVY, size=12, col=NAVY)
    bullets(s, x, 3.5, 4.2, 1.6, ["Changer un paramètre écrit dans un nouveau dossier",
                                  "Calculé sur le mix, une seule fois",
                                  "Clip de 30 s : 3000 frames (brazier), 750 (park)"], size=12, space=6)


def s_clips():
    s = new_slide("Clips de 30 s, toutes les 10 s")
    tmax, x0, x1 = 50.0, 0.9, 9.4
    X = lambda t: x0 + t / tmax * (x1 - x0)  # noqa: E731
    yw = 1.45  # frise des mots
    text(s, 0.3, yw - 0.05, 0.6, 0.3, ["mots"], size=10, col=GRAY)
    for wd in WORDS:
        if wd["start"] < tmax:
            box(s, X(wd["start"]), yw, max(X(min(wd["end"], tmax)) - X(wd["start"]), 0.02), 0.2, None,
                fill=NAVY, line=None)
    text(s, X(33.3) - 0.2, yw - 0.33, 1.6, 0.28, ["« enola gay »"], size=10, col=NAVY)
    cut = next(wd for wd in WORDS if wd["start"] < 40 < wd["end"])
    text(s, X(cut["start"]) - 0.35, yw - 0.33, 1.2, 0.28, [f"« {cut['text']} »"], size=10, col=RED, bold=True)
    line(s, x0, yw + 0.32, x1, yw + 0.32, col=GRAY, lw=1)
    for t in range(0, int(tmax) + 1, 10):
        line(s, X(t), yw + 0.27, X(t), yw + 0.37, col=GRAY, lw=1)
        text(s, X(t) - 0.3, yw + 0.37, 0.6, 0.25, [f"{t} s"], size=9, col=GRAY, align=PP_ALIGN.CENTER)
    clips = [r for r in ROWS if r["song"] == SONG][:3]
    for k, r in enumerate(clips):
        a = float(r["t0"])
        y = 2.2 + k * 0.48
        instru = r["instrumental"] == "1"
        label = (f"clip {k} : aucun mot -> cible [72] instrumental" if instru else
                 f"clip {k} : {r['n_ids']} tokens")
        box(s, X(a), y, X(a + 30) - X(a), 0.36, label, fill=PALE if not instru else WHITE,
            line=ORANGE if instru else NAVY, col=ORANGE if instru else NAVY, size=11, bold=True)
        line(s, X(a), yw + 0.32, X(a), y, col=LGRAY, lw=0.75, dash=True)
    # cible du clip 1, coupée avant « words »
    ids = np.load(TOY / "clips" / "brazier" / clips[1]["file"])["ids"]
    tail = " ".join("␣" if i == 69 else PHONES[i] for i in ids[-14:])
    text(s, 0.5, 3.75, 9.0, 0.3, ["Fin de la cible du clip 1"], size=12, bold=True, col=NAVY)
    box(s, 0.5, 4.1, 4.6, 0.42, f"... {tail}", fill=PALE, line=None, size=12, col=NAVY)
    bullets(s, 5.3, 3.75, 4.3, 1.4, [
        [(f"« {cut['text']} » coupé à 40 s : hors cible", {"col": RED})],
        "Encore audible, la CTC le met en blank",
        "Entier dans le clip suivant",
        "Jetés : clips avec seulement des mots coupés",
    ], size=12, space=4)
    n_instru = sum(r["instrumental"] == "1" for r in ROWS)
    text(s, 0.5, 4.65, 4.6, 0.5, [f"toy : {len(ROWS)} clips dont {n_instru} instrumentaux "
                                  f"({fr(100 * n_instru / len(ROWS))} %)"], size=11, col=GRAY, italic=True)


def s_splits():
    s = new_slide("Splits par chanson, jamais par clip")
    valid = toy_split()
    langs = song_langs()
    songs = sorted(langs, key=lambda x: (langs[x], x))
    # 50 carrés : une chanson chacun
    text(s, 0.5, 1.15, 4.5, 0.3, [f"Toy : {len(songs)} chansons, 5 % par langue en valid"], size=13, bold=True,
         col=NAVY)
    for i, sg in enumerate(songs):
        r, c = divmod(i, 10)
        box(s, 0.5 + c * 0.42, 1.55 + r * 0.42, 0.34, 0.34, None, fill=ORANGE if sg in valid else NAVY, line=None)
    n_tr = sum(r["song"] not in valid for r in ROWS)
    for i, (col, label) in enumerate([(NAVY, f"train : {len(songs) - len(valid)} chansons, {n_tr} clips"),
                                      (ORANGE, f"valid : {len(valid)} chansons, {len(ROWS) - n_tr} clips")]):
        box(s, 0.5, 3.75 + i * 0.35, 0.2, 0.2, None, fill=col, line=None)
        text(s, 0.78, 3.67 + i * 0.35, 4, 0.3, [label], size=11, col=TEXT)
    # pourquoi par chanson : deux clips voisins partagent 20 s
    x = 5.3
    text(s, x, 1.15, 4.2, 0.3, ["Pourquoi pas par clip ?"], size=13, bold=True, col=NAVY)
    # 1 in = 10 s : un clip fait 3 in, le suivant commence 1 in plus loin
    box(s, x, 1.6, 3.0, 0.38, "clip k", fill=NAVY, line=None, col=WHITE, size=11, bold=True, align=PP_ALIGN.LEFT,
        margin=0.1)
    box(s, x + 1.0, 2.08, 3.0, 0.38, "clip k+1", fill=ORANGE, line=None, col=WHITE, size=11, bold=True,
        align=PP_ALIGN.RIGHT, margin=0.1)
    box(s, x + 1.0, 1.52, 2.0, 1.02, None, fill=None, line=RED, dash=True, lw=1.75)
    text(s, x + 1.0, 2.56, 2.0, 0.3, ["20 s en commun"], size=10, col=RED, italic=True, align=PP_ALIGN.CENTER)
    bullets(s, x, 2.9, 4.3, 2.2, [
        "Même audio des deux côtés : valid trop optimiste",
        "Graine fixe : même split à chaque reprise",
        "Moyenne et écart-type par bande mel sur le train seul, dans stats.npz",
        "Option --ncc T : écarte les chansons mal annotées",
    ], size=12, space=6)


def s_model():
    s = new_slide("Le modèle : un CRNN causal")
    stages = [("Spectro", "[B, 80, T]", WHITE), ("Standardisation", "stats du train", PALE),
              ("3 conv causales", "32, 64, 128 canaux", PALE), ("LSTM", "1 sens, 1024", PALE),
              ("Linéaire", "[B, T, 73]", NAVY)]
    w, gap, y = 1.45, 0.42, 1.3
    for i, (name, sub, fill) in enumerate(stages):
        bx = 0.5 + i * (w + gap)
        dark = fill == NAVY
        box(s, bx, y, w, 0.8, [[(name, {"bold": True})], [(sub, {"size": 10})]], fill=fill, line=NAVY,
            col=WHITE if dark else NAVY, size=12)
        if i < len(stages) - 1:
            arrow(s, bx + w, y + 0.4, bx + w + gap, y + 0.4)
    text(s, 0.5 + 2 * (w + gap), y + 0.85, w + gap + w, 0.3, ["pooling en fréquence seulement : 80 -> 20"],
         size=10, col=GRAY, italic=True)
    # convolution causale : padding à gauche seulement
    text(s, 0.5, 2.55, 5, 0.3, ["Convolution causale (noyau 3 en temps)"], size=13, bold=True, col=NAVY)
    n, cw, x0, yy = 10, 0.42, 0.9, 3.4
    for i in range(n + 2):
        pad = i < 2
        box(s, x0 + i * cw, yy, cw - 0.04, cw - 0.04, "0" if pad else None, fill=WHITE if pad else PALE,
            line=LGRAY if pad else NAVY, dash=pad, size=9, col=GRAY)
    t = 7  # frame de sortie
    box(s, x0 + (t - 2) * cw - 0.04, yy - 0.06, 3 * cw + 0.04, cw + 0.08, None, fill=None, line=ORANGE, lw=2)
    box(s, x0 + t * cw, yy + 0.95, cw - 0.04, cw - 0.04, None, fill=ORANGE, line=None)
    arrow(s, x0 + t * cw + 0.17, yy + cw + 0.04, x0 + t * cw + 0.17, yy + 0.95, col=ORANGE)
    text(s, x0 + (t + 1) * cw, yy + 0.98, 1.6, 0.3, ["sortie à t"], size=10, col=ORANGE)
    text(s, x0, yy - 0.42, 0.9, 0.3, ["padding"], size=10, col=GRAY, italic=True)
    text(s, x0 + (t - 2) * cw - 0.1, yy - 0.42, 1.5, 0.3, ["t-2  t-1  t"], size=10, col=ORANGE)
    line(s, x0 + (t + 1) * cw - 0.02, yy - 0.15, x0 + (t + 1) * cw - 0.02, yy + cw + 0.1, col=RED, dash=True)
    text(s, x0 + (t + 1) * cw, yy + cw + 0.05, 1.5, 0.3, ["futur : jamais lu"], size=10, col=RED, italic=True)
    bullets(s, 6.0, 2.6, 3.6, 2.4, [
        "Aucune frame future : prêt pour le temps réel",
        "Test automatique : changer les frames après t ne change rien avant t",
        "Stats sauvées dans le checkpoint",
    ], size=12, space=8)


def s_training():
    s = new_slide("Entraînement avec la CTC")
    flow = [("clips .npz", "spectro + ids"), ("DataLoader", "np.load seulement"), ("CRNN", "[B, T, 73]"),
            ("Perte CTC", "blank = 71")]
    w, gap, y = 1.7, 0.45, 1.3
    for i, (name, sub) in enumerate(flow):
        bx = 0.5 + i * (w + gap)
        box(s, bx, y, w, 0.75, [[(name, {"bold": True})], [(sub, {"size": 10})]], fill=PALE, line=NAVY, col=NAVY)
        if i < len(flow) - 1:
            arrow(s, bx + w, y + 0.375, bx + w + gap, y + 0.375)
    # retour : AdamW
    xr = 0.5 + 3 * (w + gap) + w / 2
    line(s, xr, y + 0.75, xr, y + 1.15)
    line(s, xr, y + 1.15, 0.5 + 2 * (w + gap) + w / 2, y + 1.15)
    arrow(s, 0.5 + 2 * (w + gap) + w / 2, y + 1.15, 0.5 + 2 * (w + gap) + w / 2, y + 0.75)
    text(s, 0.5 + 2 * (w + gap) + w / 2 + 0.1, y + 1.17, 2.2, 0.3, ["AdamW, lr 0,001"], size=10, col=GRAY,
         italic=True)
    # fin d'époque
    text(s, 0.5, 2.85, 4.4, 0.3, ["À chaque époque"], size=13, bold=True, col=NAVY)
    box(s, 0.5, 3.25, 1.9, 0.55, "loss de valid", line=NAVY, col=NAVY)
    box(s, 2.95, 3.25, 1.9, 0.55, "meilleure ?", shape=MSO_SHAPE.DIAMOND, line=NAVY, col=NAVY, size=11)
    arrow(s, 2.4, 3.525, 2.95, 3.525)
    arrow(s, 3.9, 3.8, 3.9, 4.3, col=GREEN)
    box(s, 3.0, 4.3, 1.8, 0.45, "best.pt", fill=GREEN, line=None, col=WHITE, bold=True)
    text(s, 3.95, 3.85, 0.5, 0.3, ["oui"], size=10, col=GREEN)
    arrow(s, 1.45, 3.8, 1.45, 4.3, col=GRAY)
    text(s, 0.5, 4.3, 2.0, 0.6, ["last.pt", "history.csv"], size=11, col=GRAY, align=PP_ALIGN.CENTER, space=0)
    text(s, 0.5, 4.85, 4.5, 0.3, ["10 époques sans mieux : arrêt (early stopping)"], size=11, col=RED, italic=True)
    bullets(s, 5.4, 2.85, 4.2, 1.5, [
        "Avant tout : --overfit 10, la loss doit tendre vers 0",
        "Reprise avec --resume, au même endroit",
        "Une courbe par époque dans history.csv",
    ], size=12, space=6)
    box(s, 5.4, 4.3, 4.1, 0.6, [[("En cours sur deepeirb", {"bold": True})],
                                [("sur tout DALI, CRNN causal", {"size": 11})]], fill=ORANGE, line=None, col=WHITE,
        size=13)


def s_next():
    s = new_slide("La suite, et nos questions")
    steps = [("Fin de l'entraînement", ORANGE), ("Postériogrammes Jamendo, MUSDB", LGRAY),
             ("DTW temps réel", LGRAY), ("Comparaison au pré-entraîné", LGRAY)]
    w, gap, y = 1.85, 0.53, 1.3
    for i, (name, col) in enumerate(steps):
        bx = 0.5 + i * (w + gap)
        box(s, bx, y, w, 0.75, name, fill=col if col == ORANGE else WHITE, line=col,
            col=WHITE if col == ORANGE else GRAY, bold=True, size=12)
        if i < len(steps) - 1:
            arrow(s, bx + w, y + 0.375, bx + w + gap, y + 0.375, col=GRAY)
    bx = 0.5 + 3 * (w + gap) + w / 2
    arrow(s, bx, y + 0.75, bx, y + 1.2, col=GRAY, dash=True)
    box(s, 9.53 - 2.3, y + 1.2, 2.3, 0.5, "distillation si l'écart est grand", line=LGRAY, col=GRAY, dash=True,
        size=11)
    text(s, 0.5, 3.0, 9, 0.3, ["Questions pour vous"], size=13, bold=True, col=NAVY)
    qs = ["Long passage instrumental entre deux phrases d'un clip : blank, ou insérer le token instrumental ?",
          "Quel seuil sur le score NCC de DALI pour écarter les chansons mal alignées ?"]
    for i, q in enumerate(qs):
        yy = 3.4 + i * 0.72
        box(s, 0.5, yy, 0.45, 0.45, str(i + 1), shape=MSO_SHAPE.OVAL, fill=NAVY, line=None, col=WHITE, bold=True)
        text(s, 1.1, yy - 0.05, 8.4, 0.6, [q], size=13, anchor=MSO_ANCHOR.MIDDLE)


# ---------------------------------------------------------------- vérifications
def check():
    for k, s in enumerate(prs.slides, FIRST_NUM):
        for sh in s.shapes:
            if not sh.has_text_frame:
                continue
            for p in sh.text_frame.paragraphs:
                t = p.text
                assert ";" not in t, f"slide {k} : point-virgule dans {t!r}"
                assert not re.search(r"(?<!\.)\.(\s|$)(?!\.)", t.replace("...", "")), f"slide {k} : point dans {t!r}"
        assert len(s.shapes) > 5, f"slide {k} : pas assez de visuel"


if __name__ == "__main__":
    for build in (s_status, s_answers, s_dali, s_phonemes, s_classes, s_spectro, s_clips, s_splits, s_model,
                  s_training, s_next):
        build()
    check()
    prs.save(str(OUT))
    print("ok :", OUT, len(prs.slides), "slides")

import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
from PIL import Image, ImageDraw, ImageFont
from rapidfuzz.distance import Levenshtein

from . import DocumentParser


def errors(a: str, b: str):
    return Levenshtein.distance(a, b) / max(1, len(a)), Levenshtein.distance(
        a.split(), b.split()
    ) / max(1, len(a.split()))


def iou(a, b):
    x, y, r, s = a
    u, v, w, h = b
    inter = max(0, min(r, w) - max(x, u)) * max(0, min(s, h) - max(y, v))
    return inter / max(1, (r - x) * (s - y) + (w - u) * (h - v) - inter)


def fixture(folder, i: int):
    from reportlab.pdfgen.canvas import Canvas

    kind = i % 8
    title = "FATURA" if i % 3 == 1 and kind != 0 else "INVOICE"
    if kind == 7:
        title = "FORM"
    texts = [
        title,
        "Code: A" + str(100 + i),
        "Tutar: 120" if title == "FATURA" else "Total: 120",
    ]
    if title == "FATURA":
        texts.append("Ödeme işlemi")
    columns = kind == 4
    if columns:
        texts += ["Office", "Account"]
    table = kind in (5, 6)
    if table:
        texts += ["Item", "Count", "Book", "12"]
    coords = [(60, 60 + j * 70) for j in range(len(texts))]
    if columns:
        coords[-2:] = [(550, 60), (550, 130)]
    if table:
        coords[-4:] = [(80, 410), (80, 490), (510, 410), (510, 490)]
    im = Image.new("RGB", (960, 720), "white")
    draw = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("arial.ttf", 32)
    except OSError:
        font = ImageFont.truetype("DejaVuSans.ttf", 32)
    boxes = []
    for text, pt in zip(texts, coords):
        draw.text(pt, text, font=font, fill="gray" if kind == 3 else "black")
        boxes.append(draw.textbbox(pt, text, font=font))
    if table:
        for y in [390, 470, 550]:
            draw.line((50, y, 880, y), fill="black", width=3)
        for x in [50, 480, 880]:
            draw.line((x, 390, x, 550), fill="black", width=3)
    f = Path(folder) / str(i)
    if kind == 0:
        f = f.with_suffix(".pdf")
        c = Canvas(str(f), pagesize=(480, 360))
        c.setFont("Helvetica", 16)
        for label, (x, y) in zip(texts, coords):
            c.drawString(x / 2, 360 - y / 2 - 15, label)
        c.save()
    elif kind == 1:
        f = f.with_suffix(".pdf")
        im.save(f, resolution=144)
    else:
        f = f.with_suffix(".png")
        if kind == 2:
            im = im.rotate(90, expand=True)
        im.save(f)
    return f, texts, boxes, im, table


def run(annotate: bool = False):
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        for i in range(24):
            f, texts, boxes, im, table = fixture(folder, i)
            for clean in [False] if i % 8 == 0 else [False, True]:
                p = DocumentParser(
                    ["eng", "tur"],
                    clean=clean,
                    rotate=-90 if clean and i % 8 == 2 else 0,
                )
                t = perf_counter()
                d = p.parse(f)
                elapsed = perf_counter() - t
                blocks = d.pages[0]["blocks"]
                expected = "\n".join(texts)
                cer, wer = errors(expected, d.text)
                pairs = [
                    (iou(a, b["box"]), j, k)
                    for j, a in enumerate(boxes)
                    for k, b in enumerate(blocks)
                ]
                used = set()
                matches = {}
                for score, j, k in sorted(pairs, reverse=True):
                    if score >= 0.5 and k not in used and j not in matches:
                        matches[j] = (score, k)
                        used.add(k)
                truth = set(tuple(v.split(": ")) for v in texts if ": " in v)
                actual = {(v["name"], v["value"]) for v in d.fields}
                tp = len(truth & actual)
                order = [matches[j][1] for j in sorted(matches)]
                cells = [["Item", "Book"], ["Count", "12"]] if table else []
                acc = None
                if table:
                    acc = (
                        sum(
                            a == b
                            for a, b in zip(
                                np.ravel(cells),
                                np.ravel(d.tables[0]["rows"]) if d.tables else [],
                            )
                        )
                        / 4
                    )
                rows.append(
                    dict(
                        index=i,
                        clean=clean,
                        method=d.pages[0]["method"],
                        reference=texts,
                        boxes=boxes,
                        cells=cells,
                        expected_fields=sorted(truth),
                        text=d.text,
                        cer=cer,
                        wer=wer,
                        accuracy=max(0, 1 - cer),
                        layout_precision=len(matches) / max(1, len(blocks)),
                        layout_recall=len(matches) / len(boxes),
                        iou=sum(v[0] for v in matches.values()) / len(boxes),
                        order=int(len(order) == len(boxes) and order == sorted(order)),
                        cell_accuracy=acc,
                        precision=tp / max(1, len(actual)),
                        recall=tp / len(truth),
                        f1=2 * tp / (len(truth) + len(actual)),
                        seconds=elapsed,
                    )
                )
                if annotate and i == 5 and not clean:
                    for b in blocks:
                        ImageDraw.Draw(im).rectangle(b["box"], outline="teal", width=2)
                    im.save("docs/annotated.png")
    return dict(
        rows=rows,
        pages_per_second=len(rows) / sum(r["seconds"] for r in rows),
        peak_ram_mb=getattr(psutil.Process().memory_info(), "peak_wset", 0) / 1e6,
    )

"""Local extraction with top-left pixel coordinates."""

import csv
import hashlib
import html
import io
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import pypdfium2 as pdf
from PIL import Image, ImageOps

pdf_lock = Lock()


def preprocess(image, rotate: int = 0):
    a = np.array(
        ImageOps.autocontrast(
            image.convert("L").rotate(rotate, expand=True, fillcolor=255)
        )
    )
    a = cv2.medianBlur(a, 3)
    ink = cv2.adaptiveThreshold(
        a, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 12
    )
    segments = cv2.HoughLinesP(ink, 1, np.pi / 180, 40, minLineLength=60, maxLineGap=12)
    if segments is not None:
        angles = [
            np.degrees(np.arctan2(y2 - y, x2 - x))
            for x, y, x2, y2 in segments.reshape(-1, 4)
            if x2 > x
        ]
        small = [v for v in angles if abs(v) < 12]
        if small:
            h, w = a.shape
            ink = cv2.warpAffine(
                ink,
                cv2.getRotationMatrix2D((w / 2, h / 2), np.median(small), 1),
                (w, h),
            )
    return Image.fromarray(
        255 - cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    )


def bounds(words):
    boxes = np.array([w["box"] for w in words])
    return [int(v) for v in [*boxes[:, :2].min(0), *boxes[:, 2:].max(0)]]


def center(w):
    x, y, r, b = w["box"]
    return (x + r) / 2, (y + b) / 2


def grid(image, words):
    a = cv2.threshold(np.array(image.convert("L")), 170, 255, cv2.THRESH_BINARY_INV)[1]

    def lines(a):
        m = cv2.morphologyEx(
            a, cv2.MORPH_OPEN, np.ones((1, max(50, a.shape[1] // 9)), np.uint8)
        )
        idx = np.flatnonzero(m.sum(1) > 255 * a.shape[1] * 0.1)
        return [
            int(g.mean())
            for g in np.split(idx, np.flatnonzero(np.diff(idx) > 3) + 1)
            if len(g)
        ]

    xs, ys = lines(a.T), lines(a)
    if len(xs) < 2 or len(ys) < 2:
        return []
    cells = [["" for _ in xs[1:]] for _ in ys[1:]]
    for w in sorted(words, key=lambda w: w["box"][0]):
        x, y = center(w)
        if xs[0] < x < xs[-1] and ys[0] < y < ys[-1]:
            i, j = np.searchsorted(ys, y) - 1, np.searchsorted(xs, x) - 1
            cells[i][j] = (cells[i][j] + " " + w["text"]).strip()
    return [dict(box=[xs[0], ys[0], xs[-1], ys[-1]], rows=cells, x=xs, y=ys)]


def layout(words, width: int, height: int, tables: list):
    rows = []
    for w in sorted(words, key=lambda w: center(w)[1]):
        if not rows or abs(center(w)[1] - center(rows[-1][0])[1]) > max(
            6, (w["box"][3] - w["box"][1]) * 0.55
        ):
            rows.append([])
        rows[-1].append(w)
    blocks = []
    for row in rows:
        parts = [[]]
        for w in sorted(row, key=lambda w: w["box"][0]):
            if parts[-1] and w["box"][0] - parts[-1][-1]["box"][2] > 0.16 * width:
                parts.append([])
            parts[-1].append(w)
        for g in parts:
            box = bounds(g)
            x, y, r, b = box
            text = " ".join(w["text"] for w in g)
            kind = "paragraph"
            if tables and tables[0]["box"][1] <= y <= tables[0]["box"][3]:
                kind = "table"
            elif y < height * 0.035:
                kind = "header"
            elif y > height * 0.93:
                kind = "footer"
            elif text.startswith(("-", "•")):
                kind = "list"
            elif y < height * 0.16 and text.isupper():
                kind = "title"
            elif text.isupper():
                kind = "heading"
            blocks.append(dict(text=text, box=box, type=kind))
    return sorted(
        blocks, key=lambda w: (w["box"][0] >= width * 0.5, w["box"][1], w["box"][0])
    )


def digital(page):
    text = page.get_textpage()
    words = []
    word = []

    def flush():
        if word:
            words.append(
                dict(
                    text="".join(c["text"] for c in word),
                    box=bounds(word),
                    confidence=None,
                )
            )
        word.clear()

    for i in range(text.count_chars()):
        c = text.get_text_range(i, 1)
        if not c or c.isspace():
            flush()
            continue
        x, y, r, b = text.get_charbox(i)
        if word and (
            abs(word[-1]["box"][3] - 2 * (page.get_height() - y)) > 15
            or 2 * x - word[-1]["box"][2] > 12
        ):
            flush()
        word.append(
            dict(
                text=c,
                box=[
                    2 * x,
                    2 * (page.get_height() - b),
                    2 * r,
                    2 * (page.get_height() - y),
                ],
            )
        )
    flush()
    return words


@dataclass
class Document:
    id: str
    pages: list
    metadata: dict
    warnings: list

    @property
    def text(self):
        return "\n".join(b["text"] for p in self.pages for b in p["blocks"])

    @property
    def tables(self):
        return [t for p in self.pages for t in p["tables"]]

    @property
    def fields(self):
        return [f for p in self.pages for f in p["fields"]]

    def export(self, path: str):
        dest = Path(path)
        with dest.open("w", encoding="utf8", newline="") as f:
            if dest.suffix == ".json":
                json.dump(asdict(self), f, ensure_ascii=False, indent=2)
            elif dest.suffix == ".csv":
                for table in self.tables:
                    csv.writer(f).writerows(table["rows"])
            elif dest.suffix == ".html":
                for table in self.tables:
                    f.write(
                        "<table>"
                        + "".join(
                            "<tr>"
                            + "".join("<td>" + html.escape(v) + "</td>" for v in row)
                            + "</tr>"
                            for row in table["rows"]
                        )
                        + "</table>"
                    )
            elif dest.suffix in (".md", ".txt"):
                f.write(self.text)
            else:
                raise ValueError("Unsupported export")


class DocumentParser:
    def __init__(
        self,
        languages=("eng",),
        ocr: str = "auto",
        clean: bool = False,
        rotate: int = 0,
        limit: int = 20_000_000,
        pages: int = 50,
        pixels: int = 16_000_000,
        timeout: float = 20,
        min_text: int = 5,
        schema=None,
        tessdata=None,
    ):
        self.lang = "+".join(languages)
        self.mode, self.clean, self.rotate = ocr, clean, rotate
        self.limit, self.pages, self.pixels, self.timeout, self.minimum = (
            limit,
            pages,
            pixels,
            timeout,
            min_text,
        )
        self.path = tessdata or os.environ.get("TESSDATA_PREFIX", "tessdata")
        self.schema = schema or {"generic": r"^([\w ]{1,40})\s*:\s*(.+)$"}

    def recognize(self, image):
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("worker.py")),
                self.lang,
                str(self.path),
            ],
            input=buf.getvalue(),
            capture_output=True,
            timeout=self.timeout,
            check=True,
        )
        return json.loads(result.stdout)

    def check(self, w, h):
        if w * h > self.pixels or min(w, h) <= 0:
            raise ValueError("Page exceeds pixel limit")

    def page(self, image, words: list, index: int, has_image: bool):
        embedded = bool(words)
        use = self.mode == "always" or (
            self.mode == "auto" and sum(len(w["text"]) for w in words) < self.minimum
        )
        if use:
            if self.clean or self.rotate:
                image = preprocess(image, self.rotate)
            raster = np.array(image.convert("L"))
            for table in grid(image, []):
                for x in table["x"]:
                    raster[:, max(0, x - 3) : x + 4] = 255
                for y in table["y"]:
                    raster[max(0, y - 3) : y + 4, :] = 255
            words = self.recognize(Image.fromarray(raster))
        tables = grid(image, words)
        blocks = layout(words, *image.size, tables)
        fields = []
        for b in blocks:
            for key, pattern in self.schema.items():
                match = re.search(pattern, b["text"])
                if match:
                    fields.append(
                        dict(
                            name=match.group(1).strip() if key == "generic" else key,
                            value=match.groups()[-1].strip(),
                            box=b["box"],
                            page=index,
                        )
                    )
        return dict(
            number=index,
            width=image.width,
            height=image.height,
            embedded=embedded,
            image=has_image,
            method="ocr" if use else "digital",
            words=words,
            blocks=blocks,
            tables=tables,
            fields=fields,
        )

    def parse(self, path: str, page_number: int | None = None) -> Document:
        f = Path(path)
        if f.stat().st_size > self.limit:
            raise ValueError("File too large")

        def indices(n):
            if n > self.pages or (
                page_number is not None and not 1 <= page_number <= n
            ):
                raise ValueError("Invalid page range")
            return range(n) if page_number is None else [page_number - 1]

        data = []
        meta = {}
        try:
            if f.suffix.lower() == ".pdf":
                with pdf_lock, pdf.PdfDocument(str(f)) as doc:
                    meta = doc.get_metadata_dict()
                    meta["page_count"] = len(doc)
                    for i in indices(len(doc)):
                        page = doc[i]
                        self.check(*[np.ceil(v * 2) for v in page.get_size()])
                        data.append(
                            self.page(
                                page.render(scale=2).to_pil(),
                                digital(page),
                                i + 1,
                                any(
                                    page.get_objects(
                                        filter=[pdf.raw.FPDF_PAGEOBJ_IMAGE]
                                    )
                                ),
                            )
                        )
            else:
                with Image.open(f) as img:
                    if img.format not in ("PNG", "JPEG", "TIFF"):
                        raise ValueError("Unsupported input")
                    meta.update(page_count=img.n_frames, format=img.format)
                    for i in indices(img.n_frames):
                        img.seek(i)
                        self.check(*img.size)
                        data.append(
                            self.page(
                                ImageOps.exif_transpose(img).convert("RGB"),
                                [],
                                i + 1,
                                True,
                            )
                        )
        except (pdf.PdfiumError, OSError) as e:
            raise ValueError("Unreadable or encrypted document") from e
        return Document(
            hashlib.sha256(f.read_bytes()).hexdigest(),
            data,
            meta,
            ["No text detected" for p in data if not p["words"]],
        )

    def batch(self, directory: str, workers: int = 1, cancel=None, progress=None):
        files = sorted(
            f
            for f in Path(directory).iterdir()
            if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".pdf")
        )

        def process(f):
            if cancel and cancel.is_set():
                return None
            return self.parse(f)

        with ThreadPoolExecutor(workers) as pool:
            for i, d in enumerate(pool.map(process, files)):
                if d is not None:
                    if progress:
                        progress(i + 1, len(files))
                    yield d


def classifier(texts, labels):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    return make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(texts, labels)


def command(action: str, **cfg):
    if action == "benchmark":
        from .study import run

        return run(**cfg)
    path = cfg.pop("path")
    if action == "ocr":
        cfg["ocr"] = "always"
    parser = DocumentParser(**cfg)
    if action == "batch":
        return [asdict(d) for d in parser.batch(path)]
    d = parser.parse(path)
    return {
        "inspect": d.metadata,
        "fields": d.fields,
        "tables": d.tables,
        "layout": [p["blocks"] for p in d.pages],
    }.get(action, asdict(d))

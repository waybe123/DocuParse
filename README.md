![Symbol](docs/logo.svg)
# DocuParse

A local document intelligence SDK featuring hybrid OCR, document layout analysis, table extraction, structured field recognition, and reproducible document benchmarks.

## Install

Tested locally on Windows 11 x64 with CPython 3.12.16. Python 3.10 and 3.11 are targets only. Use a dedicated environment.

```sh
python -m pip install "git+https://github.com/waybe123/DocuParse.git@v1.0.0"
docuparse --help
```

For experiments clone the repository and run `python -m pip install -e ".[dev,extras]"`. See [API](docs/API.md), [dependency notes](THIRD_PARTY.md) and [raw measurements](benchmarks/summary.json). Reproduce tests with `pytest --cov=docuparse`.

## Python example

```python
from tempfile import TemporaryDirectory

from docuparse import DocumentParser
from docuparse.study import fixture

with TemporaryDirectory() as folder:
    file, *_ = fixture(folder, 0)
    doc = DocumentParser().parse(file)
    print(doc.text, doc.fields)
```

## Local pipeline

```mermaid
flowchart LR
 File --> Limits --> PDFium
 PDFium --> Characters --> Geometry
 PDFium --> Raster
 TIFF --> Raster
 Raster --> Grid --> Tesseract --> Geometry
 Geometry --> Fields
 Geometry --> Cells
```

Set TESSDATA_PREFIX to a directory containing eng.traineddata and tur.traineddata from tessdata_fast. Install extras for the fixture generator. Use `docuparse extract --config configs/example.json` after placing invoice.pdf in the working directory. inspect, ocr, layout, tables, fields and batch share the config. For batch use a directory path. Document.export selects JSON, plain text, plain Markdown, CSV or HTML table data by suffix. Treat exported cell contents as untrusted when importing into spreadsheets.

The PDF text threshold defaults to five characters. All boxes are top-left pixels after transformation, PDFs rendered at 2×. Digital character boxes are grouped into words. A fixed column midpoint orders lines. OpenCV finds a single ruled grid. Its lines are masked for OCR and words assigned by center. Field patterns use same-line values. OCR confidence is an engine score. classifier trains a user-labeled TF-IDF logistic model separately. No bundled classifier.

## Controlled evaluation

Run `python benchmarks/run.py` then `python benchmarks/plot.py`. 24 generated pages include three digital PDFs and 21 OCR pages evaluated twice. Arial on Windows, DejaVu Sans fallback. For example, page 5 yielded Code A105 and Total 120 with table rows [Item, Book] and [Count, 12].

![Annotated example](docs/annotated.png)
![OCR comparison](docs/quality.png)

Mean OCR CER and WER fell from 14.29% to zero on these deliberately simple fixtures. Rotated inputs receive a known correction angle during preprocessing. This advantage explains the large difference. Table cells matched all six synthetic grids. Layout uses one-to-one box matching at IoU ≥ 0.5, ignoring category. Unmatched boxes contribute zero to mean IoU. Order requires every reference matched in sequence. Process peak excludes OCR child memory.

Limitations include rotated PDF text coordinates, multi-grid and borderless tables, merged cells, overlapping columns, semantic image regions and handwriting. Set file, page, pixel and OCR time limits for your workload. PDFium calls are serialized. OCR runs in a child process. Neither is a security sandbox.

import json
import os
import subprocess

import pytest
from PIL import Image

from docuparse import DocumentParser, classifier, layout, preprocess
from docuparse.study import errors, fixture, iou


def test_pdf(tmp_path):
    f, *_ = fixture(tmp_path, 0)
    p = DocumentParser()
    d = p.parse(f)
    assert "INVOICE" in d.text and d.fields[0]["value"] == "A100"
    out = tmp_path / "file.json"
    d.export(out)
    assert json.loads(out.read_text())["pages"][0]["embedded"]
    assert len(list(p.batch(tmp_path))) == 1
    with pytest.raises(ValueError):
        DocumentParser(limit=1).parse(f)
    f.write_bytes(b"invalid")
    with pytest.raises(ValueError):
        p.parse(f)


def test_layout():
    words = [dict(text="A", box=[5, 40, 10, 60]), dict(text="B", box=[70, 10, 90, 20])]
    assert layout(words, 100, 100, [])[0]["text"] == "A"
    assert errors("one", "ore") == pytest.approx((1 / 3, 1))
    assert iou([1, 2, 3, 4], [1, 2, 3, 4]) == 1
    assert preprocess(Image.new("L", (100, 200)), 90).size == (200, 100)
    assert (
        classifier(
            [
                "invoice fee",
                "receipt paid",
                "letter dear",
                "report monthly",
                "unknown",
                "form name",
            ],
            list(range(6)),
        ).predict(["invoice"])[0]
        == 0
    )


def test_timeout():
    with pytest.raises(subprocess.TimeoutExpired):
        DocumentParser(timeout=0.0001).recognize(Image.new("L", (100, 100)))


@pytest.mark.skipif(not os.getenv("TESSDATA_PREFIX"), reason="needs eng and tur")
def test_scans(tmp_path):
    for i in [1, 5]:
        f, *_ = fixture(tmp_path, i)
        d = DocumentParser(["eng", "tur"]).parse(f)
        assert d.pages[0]["method"] == "ocr"
        if i == 5:
            assert d.tables[0]["rows"][0][0] == "Item"
        else:
            assert "FATURA" in d.text

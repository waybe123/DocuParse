"""Isolated Tesseract worker. Only accepts raster bytes from the parent."""

import io
import json
import sys

import tesserocr as t
from PIL import Image


def read(image, lang: str, path: str) -> list:
    words = []
    with t.PyTessBaseAPI(path=path, lang=lang, psm=t.PSM.SPARSE_TEXT) as api:
        api.SetImage(image)
        api.Recognize()
        iterator = api.GetIterator()
        if iterator:
            for item in t.iterate_level(iterator, t.RIL.WORD):
                try:
                    text = item.GetUTF8Text(t.RIL.WORD)
                    if text:
                        words.append(
                            dict(
                                text=text.strip(),
                                box=list(item.BoundingBox(t.RIL.WORD)),
                                confidence=item.Confidence(t.RIL.WORD),
                            )
                        )
                except RuntimeError:
                    continue
    return words


if __name__ == "__main__":
    print(
        json.dumps(read(Image.open(io.BytesIO(sys.stdin.buffer.read())), *sys.argv[1:]))
    )

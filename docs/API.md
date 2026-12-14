# Call signatures

## cli

- `main()` 

## study

- `errors(a: str, b: str)` 

- `iou(a, b)` 

- `fixture(folder, i: int)` 

- `run(annotate: bool=False)` 

## worker

- `read(image, lang: str, path: str)` 

## __init__

- `preprocess(image, rotate: int=0)` 

- `bounds(words)` 

- `center(w)` 

- `grid(image, words)` 

- `layout(words, width: int, height: int, tables: list)` 

- `digital(page)` 

- `Document.text(self)` 

- `Document.tables(self)` 

- `Document.fields(self)` 

- `Document.export(self, path: str)` 

- `DocumentParser.__init__(self, languages=('eng',), ocr: str='auto', clean: bool=False, rotate: int=0, limit: int=20000000, pages: int=50, pixels: int=16000000, timeout: float=20, min_text: int=5, schema=None, tessdata=None)` 

- `DocumentParser.recognize(self, image)` 

- `DocumentParser.check(self, w, h)` 

- `DocumentParser.page(self, image, words: list, index: int, has_image: bool)` 

- `DocumentParser.parse(self, path: str, page_number: int | None=None)` 

- `DocumentParser.batch(self, directory: str, workers: int=1, cancel=None, progress=None)` 

- `classifier(texts, labels)` 

- `command(action: str, **cfg)`

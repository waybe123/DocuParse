from tempfile import TemporaryDirectory

from docuparse import DocumentParser
from docuparse.study import fixture

with TemporaryDirectory() as folder:
    file, *_ = fixture(folder, 0)
    doc = DocumentParser().parse(file)
    print(doc.text, doc.fields)

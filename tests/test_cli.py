import sys

import pytest

from docuparse import cli


def test_version(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["docuparse", "--version"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    assert "1.0.0" in capsys.readouterr().out

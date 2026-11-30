import os
from pathlib import Path

import pytest

from app.config import Settings


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for name in os.environ.copy():
        if name.lower() in Settings.model_fields:
            monkeypatch.delenv(name)

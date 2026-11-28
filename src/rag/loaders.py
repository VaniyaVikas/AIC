"""Document loaders (PDF, DOCX, TXT, CSV, Markdown, HTML) with validation."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from src.core.exceptions import ValidationFailedError

SUPPORTED_TYPES = {"pdf", "docx", "txt", "csv", "md", "html"}
_ALIASES = {"markdown": "md", "htm": "html"}


@dataclass
class LoadedSection:
    text: str
    meta: dict = field(default_factory=dict)


def detect_type(filename: str) -> str:
    ext = Path(filename).suffix.lower().lstrip(".")
    ext = _ALIASES.get(ext, ext)
    if ext not in SUPPORTED_TYPES:
        raise ValidationFailedError(
            f"Unsupported file type '.{ext}'. Supported: {', '.join(sorted(SUPPORTED_TYPES))}"
        )
    return ext


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _load_pdf(path: Path) -> list[LoadedSection]:
    from pypdf import PdfReader

    try:
        reader = PdfReader(str(path))
        return [
            LoadedSection(t, {"page": i + 1})
            for i, page in enumerate(reader.pages)
            if (t := (page.extract_text() or "").strip())
        ]
    except Exception as exc:
        raise ValidationFailedError("Could not read PDF (corrupt or encrypted)") from exc


def _load_docx(path: Path) -> list[LoadedSection]:
    import docx

    try:
        d = docx.Document(str(path))
    except Exception as exc:
        raise ValidationFailedError("Could not read DOCX file") from exc
    parts = [p.text for p in d.paragraphs if p.text.strip()]
    for table in d.tables:
        for row in table.rows:
            parts.append(" | ".join(c.text.strip() for c in row.cells))
    return [LoadedSection("\n".join(parts))] if parts else []


def _load_csv(path: Path) -> list[LoadedSection]:
    with path.open(encoding="utf-8", errors="replace", newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return []
    header, body = rows[0], rows[1:]
    sections = []
    for i, row in enumerate(body, start=2):
        line = "; ".join(f"{h}: {v}" for h, v in zip(header, row, strict=False))
        sections.append(LoadedSection(line, {"row": i}))
    return sections


def _load_html(path: Path) -> list[LoadedSection]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(_read_text(path), "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = soup.get_text("\n", strip=True)
    return [LoadedSection(text)] if text else []


def load_document(path: Path, file_type: str) -> list[LoadedSection]:
    loaders = {
        "pdf": _load_pdf, "docx": _load_docx, "csv": _load_csv, "html": _load_html,
        "txt": lambda p: [LoadedSection(t)] if (t := _read_text(p).strip()) else [],
        "md": lambda p: [LoadedSection(t)] if (t := _read_text(p).strip()) else [],
    }  # fmt: skip
    sections = loaders[file_type](path)
    if not sections:
        raise ValidationFailedError("Document contains no extractable text")
    return sections

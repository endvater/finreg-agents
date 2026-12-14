"""Eingabegrenzen und sichere Exporte für die Streamlit-Oberfläche."""

from __future__ import annotations

from pathlib import Path

MAX_UPLOAD_FILES = 20
MAX_UPLOAD_FILE_BYTES = 20 * 1024 * 1024
MAX_UPLOAD_TOTAL_BYTES = 50 * 1024 * 1024
UPLOAD_FOLDERS = {
    "pdf": "pdfs",
    "xlsx": "excel",
    "csv": "excel",
    "json": "interviews",
    "yaml": "interviews",
    "yml": "interviews",
    "txt": "interviews",
    "log": "logs",
    "png": "screenshots",
    "jpg": "screenshots",
    "jpeg": "screenshots",
}
UPLOAD_EXTENSIONS = frozenset(UPLOAD_FOLDERS)


def upload_path(name: str) -> Path:
    """Einheitliche Dateiendungen auch auf Dateisystemen mit Groß-/Kleinschreibung."""
    filename = Path(Path(name).name)
    suffix = filename.suffix.lower()
    return Path(UPLOAD_FOLDERS[suffix[1:]]) / filename.with_suffix(suffix)


def validate_uploads(files) -> str | None:
    """Prüft Anzahl, Typ und Größe vor dem Schreiben auf den Server."""
    if len(files) > MAX_UPLOAD_FILES:
        return f"Höchstens {MAX_UPLOAD_FILES} Dateien pro Upload erlaubt."
    total = 0
    targets = set()
    for file in files:
        try:
            target = upload_path(file.name)
        except KeyError:
            return f"Dateityp nicht zugelassen: {file.name}"
        if target in targets:
            return f"Doppelter Dateiname: {target.name}"
        targets.add(target)
        if file.size > MAX_UPLOAD_FILE_BYTES:
            return f"Datei überschreitet {MAX_UPLOAD_FILE_BYTES // 1024**2} MiB: {file.name}"
        total += file.size
        if total > MAX_UPLOAD_TOTAL_BYTES:
            return f"Upload überschreitet insgesamt {MAX_UPLOAD_TOTAL_BYTES // 1024**2} MiB."
    return None


def safe_csv_cell(value):
    """Verhindert, dass ein exportierter Text als Tabellenformel ausgewertet wird."""
    if not isinstance(value, str):
        return value
    if value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(
        ("\t", "\r", "\n")
    ):
        return "'" + value
    return value

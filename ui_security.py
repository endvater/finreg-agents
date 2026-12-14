"""Eingabegrenzen und sichere Exporte für die Streamlit-Oberfläche."""

from __future__ import annotations

MAX_UPLOAD_FILES = 20
MAX_UPLOAD_FILE_BYTES = 20 * 1024 * 1024
MAX_UPLOAD_TOTAL_BYTES = 50 * 1024 * 1024
UPLOAD_EXTENSIONS = {
    "pdf",
    "xlsx",
    "csv",
    "json",
    "yaml",
    "yml",
    "txt",
    "log",
    "png",
    "jpg",
    "jpeg",
}


def validate_uploads(files) -> str | None:
    """Prüft Anzahl, Typ und Größe vor dem Schreiben auf den Server."""
    if len(files) > MAX_UPLOAD_FILES:
        return f"Höchstens {MAX_UPLOAD_FILES} Dateien pro Upload erlaubt."
    total = 0
    for file in files:
        extension = file.name.rsplit(".", 1)[-1].lower()
        if extension not in UPLOAD_EXTENSIONS:
            return f"Dateityp nicht zugelassen: {file.name}"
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

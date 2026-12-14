"""Regressionsprüfungen für Zugriff, Uploads und CSV-Ausgabe."""

import csv
import io
from types import SimpleNamespace

from ui_security import (
    MAX_UPLOAD_FILES,
    MAX_UPLOAD_FILE_BYTES,
    MAX_UPLOAD_TOTAL_BYTES,
    safe_csv_cell,
    upload_path,
    validate_uploads,
)


def _file(name, size):
    return SimpleNamespace(name=name, size=size)


def test_upload_limits_apply_before_file_write():
    assert validate_uploads([_file("beleg.pdf", 1024)]) is None
    assert validate_uploads([_file("beleg.exe", 1024)])
    assert validate_uploads([_file("beleg.pdf", MAX_UPLOAD_FILE_BYTES + 1)])
    assert validate_uploads([_file(f"{i}.pdf", 1) for i in range(MAX_UPLOAD_FILES + 1)])
    assert validate_uploads(
        [_file(f"{i}.pdf", MAX_UPLOAD_FILE_BYTES) for i in range(3)]
    )
    assert MAX_UPLOAD_TOTAL_BYTES < MAX_UPLOAD_FILES * MAX_UPLOAD_FILE_BYTES


def test_csv_export_disables_formula_evaluation():
    values = [
        '=HYPERLINK("https://example.invalid")',
        "+SUM(1,2)",
        "-1+2",
        "@SUM(1)",
        "  =1+1",
        "\t=1+1",
        "normal",
    ]
    output = io.StringIO()
    writer = csv.writer(output)
    for value in values:
        writer.writerow([safe_csv_cell(value)])
    parsed = [row[0] for row in csv.reader(io.StringIO(output.getvalue()))]
    assert parsed == ["'" + value for value in values[:-1]] + ["normal"]
    assert safe_csv_cell(0.7) == 0.7


def test_yaml_upload_is_ingested_as_an_interview(tmp_path):
    from ingestion.ingestor import GwGIngestor

    path = tmp_path / upload_path("../fragebogen.YML")
    path.parent.mkdir()
    path.write_text("antwort: Dokumentierte Risikoanalyse", encoding="utf-8")
    docs = GwGIngestor().ingest_directory(str(tmp_path))
    assert len(docs) == 1 and docs[0].metadata["input_type"] == "interview"
    assert "Dokumentierte Risikoanalyse" in docs[0].text
    assert validate_uploads([_file("fragebogen.yml", 1), _file("fragebogen.YML", 2)])


def test_default_compose_binding_is_loopback_only():
    from pathlib import Path
    import yaml

    config = yaml.safe_load(Path("compose.yaml").read_text())
    assert config["services"]["finreg-agents"]["ports"] == ["127.0.0.1:9000:9000"]

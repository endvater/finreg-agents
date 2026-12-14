"""Atomic checkpoints. Restore only complete, versioned findings from the same input."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from agents.provenance import ClaimProvenance, CorroborationStatus
from agents.pruef_agent import Befund, Bewertung


def fingerprint(documents, **settings):
    # LlamaIndex assigns new node IDs on each import. Bind to the actual content instead.
    hashes = []
    for doc in documents:
        metadata = getattr(doc, "metadata", {})
        digest = hashlib.sha256(getattr(doc, "text", "").encode()).hexdigest()
        hashes.append(
            [
                metadata.get("source"),
                metadata.get("input_type"),
                metadata.get("file_hash"),
                digest,
            ]
        )
    data = json.dumps([settings, hashes], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _write(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", delete=False
    ) as handle:
        temp = Path(handle.name)
        try:
            json.dump(data, handle, ensure_ascii=False)
        except (TypeError, ValueError, OSError):
            temp.unlink(missing_ok=True)
            raise
    temp.replace(path)


def _checksum(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def save(directory, sections, signature, stats, budget, marked, paused):
    rows = []
    for section in sections:
        fields = []
        for b in section.befunde:
            raw = asdict(b)
            raw["id"] = raw.pop("prueffeld_id")
            fields.append(raw)
        rows.append(
            {"id": section.sektion_id, "titel": section.titel, "befunde": fields}
        )
    # One atomic file is authoritative. The sidecar is for display only.
    rows[0]["checkpoint"] = {
        "version": 2,
        "signature": signature,
        "stats": stats,
        "paused": paused,
        "complete": sum(len(r["befunde"]) for r in rows),
    }
    rows[0]["checkpoint"]["checksum"] = _checksum(rows)
    _write(directory / "checkpoint_latest.json", rows)
    _write(
        directory / "checkpoint_meta.json",
        {
            "audit_id": stats["audit_id"],
            "review_budget": budget,
            "review_markierte_felder": marked,
            "review_budget_erreicht": bool(paused and budget and marked >= budget),
            "fortsetzung_erforderlich": paused,
        },
    )


def restore(directory, signature, expected):
    path = directory / "checkpoint_latest.json"
    if not path.exists():
        raise ValueError("Kein Checkpoint für die Fortsetzung gefunden.")
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
        meta = rows[0]["checkpoint"]
        if meta["version"] != 2 or meta["signature"] != signature:
            raise ValueError(
                "Checkpoint passt nicht zur Eingabe, zum Institut, Katalog oder zur Konfiguration."
            )
        checksum = meta.pop("checksum")
        if checksum != _checksum(rows):
            raise ValueError("Prüfsumme des Checkpoints stimmt nicht.")
        restored = {}
        for section in rows:
            for field in section["befunde"]:
                key = (section["id"], field.pop("id"))
                if key in restored or key not in expected:
                    raise ValueError(
                        "Doppeltes oder unbekanntes Prüffeld im Checkpoint."
                    )
                field["bewertung"] = Bewertung(field["bewertung"])
                for cp in field["claim_provenance"]:
                    cp["status"] = CorroborationStatus(cp["status"])
                field["claim_provenance"] = [
                    ClaimProvenance(**cp) for cp in field["claim_provenance"]
                ]
                restored[key] = Befund(prueffeld_id=key[1], **field)
        stats = meta["stats"]
        if (
            len(restored) != meta["complete"]
            or len(stats["details"]) != len(restored)
            or not stats["audit_id"]
        ):
            raise ValueError("Unvollständiger Bearbeitungsstand im Checkpoint.")
        return restored, stats
    except (IndexError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(
            "Unvollständiger oder veralteter Checkpoint. Bitte neu starten."
        ) from exc

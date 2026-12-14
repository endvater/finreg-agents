"""
FinRegAgents – Multi-Regulatorik Audit-Pipeline (v2)
Unterstützte Regulatorik: GwG, DORA, MaRisk, WpHG, MaComp, MiCAR, AMLR, KWG/CRR

Änderungen gegenüber v1:
  - Kein globaler LlamaIndex-State (Settings) mehr → index-lokale Konfiguration
  - Checkpoint-Mechanismus: Zwischenergebnisse werden nach jeder Sektion gesichert
  - Keine Mutation des Katalog-Dicts
  - Dynamische Regulatorik-Labels im Report
  - CLI-Standard Ollama mit lokaler Verarbeitung für vertrauliche Dokumente
  - Retry-Logik bei API-Fehlern

Verwendung CLI:
    python pipeline.py --input ./docs --institution "Musterbank AG" --regulatorik gwg
    python pipeline.py --input ./docs --regulatorik dora
    python pipeline.py --input ./docs --regulatorik marisk --sektionen M01 M06
    python pipeline.py --input ./docs --regulatorik wphg --data-class public --provider anthropic --model claude-opus-4-5

Oder als Python-Modul:
    from pipeline import AuditPipeline
    pipeline = AuditPipeline(input_dir="./docs", institution="Musterbank AG", regulatorik="dora")
    report_paths = pipeline.run()
"""

import argparse
import hashlib
import json
import logging
import os
import random
import sys
import time
import warnings
from uuid import uuid4
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from governance import checkpoint
from agents.pruef_agent import (
    validate_context,
    Befund,
    Bewertung,
    SYSTEM_PROMPTS,
    ADVERSARIAL_SYSTEM_PROMPTS,
    SYSTEM_PROMPT_TEMPLATE,
    ADVERSARIAL_PROMPT_TEMPLATE,
)

from ingestion.ingestor import GwGIngestor
from ingestion.relevance_classifier import EvidenceRelevanceClassifier
from agents.pruef_agent import PrueferAgent, Sektionsergebnis, SEKTION_REVIEW_ESCALATION
from agents.skeptiker_agent import (
    SkeptikerAgent,
    merge_befund_skeptiker,
    SKEPTIKER_SYSTEM_PROMPT,
)
from agents.llm_factory import list_providers, default_model
from agents.embedding_factory import (
    build_embedding,
    list_embedding_providers,
)
from reports.bericht_generator import BerichtGenerator

# Governance-Paket (QS-/Epistemik-Anforderungen, siehe docs/anforderungen-thinking-agentic.md)
from governance import trace as gov_trace
from governance import cost as gov_cost
from governance import routing as gov_routing
from governance import monitoring as gov_monitoring
from governance import evaluation as gov_eval
from governance.schemas import validate_befund

load_dotenv()
logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
# Custom Exceptions
# ------------------------------------------------------------------ #
class ReviewBudgetExceeded(Exception):
    """Raised when the review budget has been reached during the pipeline run."""

    pass


# ------------------------------------------------------------------ #
# Katalog-Registry
# ------------------------------------------------------------------ #
KATALOG_REGISTRY = {
    "gwg": "catalog/gwg_catalog.json",
    "dora": "catalog/dora_catalog.json",
    "marisk": "catalog/marisk_catalog.json",
    "wphg": "catalog/wphg_catalog.json",
    "amlr": "catalog/amlr_catalog.json",
    "micar": "catalog/micar_catalog.json",
    "macomp": "catalog/macomp_catalog.json",
    "kwg_crr": "catalog/kwg_crr_catalog.json",
}

KATALOG_LABELS = {
    "gwg": "GwG-Sonderprüfung (AML/CFT)",
    "dora": "DORA – Digital Operational Resilience Act",
    "marisk": "MaRisk-Prüfung",
    "wphg": "WpHG / MaComp-Prüfung",
    "amlr": "EU-AML-Paket (AMLR / AMLD6 / AMLA)",
    "micar": "MiCAR – Markets in Crypto-Assets",
    "macomp": "MaComp – WpHG-Compliance",
    "kwg_crr": "KWG / CRR III / CRD VI",
}


# ------------------------------------------------------------------ #
# Pipeline
# ------------------------------------------------------------------ #
def _index_node_id(position, document):
    # Der Vektorindex nutzt die ID zur Auflösung identischer Ähnlichkeitswerte.
    return f"{document.node_id}-{position}"


class AuditPipeline:
    """
    Multi-Regulatorik Audit-Pipeline mit Confidence-Scoring und Validierung.
    """

    def __init__(
        self,
        input_dir: str,
        institution: str = "Prüfinstitut",
        regulatorik: str = "gwg",
        catalog_path: str = None,
        output_dir: str = "./reports/output",
        provider: str = "anthropic",
        model: str | None = None,
        embedding_provider: str | None = None,
        embedding_model: str | None = None,
        sektionen_filter: list = None,
        top_k: int = 8,
        verbose: bool = True,
        verbose_token_details: bool = False,
        evidence_relevance_filter: bool = False,
        skeptiker: bool = False,
        skeptiker_only_konform: bool = False,
        adversarial: bool = False,
        use_relevance_filter: bool = False,
        review_budget: int | None = None,
        resume: bool = False,
        local_embeddings: bool = False,
        data_class: str = "confidential",
        enforce_routing: bool = True,
        api_key: str | None = None,
    ):
        self.input_dir = input_dir
        self._api_key = api_key
        self.institution = institution
        self.regulatorik = regulatorik
        self.output_dir = output_dir
        self.provider = provider
        self.model = model or default_model(provider)
        # Die Datenklasse ist verbindlich, auch für Aufrufer der früheren API.
        self.data_class = data_class
        if not enforce_routing:
            warnings.warn(
                "enforce_routing=False ist veraltet. Vertrauliche Daten erfordern "
                "lokale Verarbeitung. Unzulässige Provider führen zum Abbruch.",
                DeprecationWarning,
                stacklevel=2,
            )
        self.enforce_routing = enforce_routing
        self._configured_provider = self.provider
        self._configured_embedding = embedding_provider
        self._route = None
        self._route_enforced = False
        self.local_embeddings = local_embeddings
        # --local-embeddings erzwingt FastEmbed, sofern kein expliziter Provider gesetzt ist.
        if self.local_embeddings and embedding_provider is None:
            embedding_provider = "fastembed"
        self.embedding_provider = embedding_provider or "fastembed"
        self.embedding_model = embedding_model  # None → Provider-Default in factory
        self.sektionen_filter = sektionen_filter
        self.top_k = top_k
        self.verbose = verbose
        self.verbose_token_details = verbose_token_details
        self.review_budget = review_budget
        if self.review_budget is not None and self.review_budget < 1:
            raise ValueError("review_budget muss >= 1 sein")
        self.evidence_relevance_filter = evidence_relevance_filter
        self.skeptiker = skeptiker
        self.skeptiker_only_konform = skeptiker_only_konform
        self._reset_stats()
        self.adversarial = adversarial
        self.use_relevance_filter = use_relevance_filter
        self.resume = resume

        # Katalogpfad auflösen
        base = Path(__file__).parent
        if catalog_path:
            self.catalog_path = Path(catalog_path)
        elif regulatorik in KATALOG_REGISTRY:
            self.catalog_path = base / KATALOG_REGISTRY[regulatorik]
        else:
            raise ValueError(
                f"Unbekannte Regulatorik: '{regulatorik}'. "
                f"Verfügbar: {list(KATALOG_REGISTRY.keys())}"
            )

    def _reset_stats(self):
        self.run_token_stats = {
            "audit_id": uuid4().hex,
            "version": "1.0",
            "gesamt": {"input": 0, "output": 0, "total": 0},
            "nach_agent": {
                "pruefer": {"input": 0, "output": 0, "total": 0},
                "skeptiker": {"input": 0, "output": 0, "total": 0},
            },
            "details": [],
        }

    def _resolve_routing(self):
        """Erzwingt lokale Verarbeitung für geschützte Datenklassen."""
        route = gov_routing.decide_route(
            self.data_class,
            risk_class="mittel",
            configured_provider=self._configured_provider,
        )
        self._route = route
        # Die alte API verzichtet nur auf den automatischen Anbieterwechsel.
        # Die lokale Verarbeitung wird vor der Ingestion in run() geprüft.
        if not route.requires_local or not self.enforce_routing:
            return route
        # Durchsetzung: LLM auf lokalen Provider zwingen
        if self.provider not in gov_routing.LOCAL_PROVIDERS:
            self.provider = route.provider
            # Lokales Modell per OLLAMA_MODEL überschreibbar (z. B. kleines Modell
            # für Tests/Ressourcensparen); sonst Provider-Default.
            self.model = os.environ.get("OLLAMA_MODEL") or default_model(route.provider)
            self._route_enforced = True
            self._log(
                f"   🔒 Routing erzwungen: vertrauliche Daten → lokales LLM "
                f"'{self.provider}/{self.model}' statt '{self._configured_provider}'."
            )
        # Embeddings senden ebenfalls Dokumentinhalt → ebenfalls lokal erzwingen
        if (self.embedding_provider or "") not in gov_routing.LOCAL_PROVIDERS:
            self.embedding_provider = "fastembed"
            self.embedding_model = None
            self.local_embeddings = True
            self._log(
                "   🔒 Embeddings erzwungen lokal: fastembed (kein Datenabfluss)."
            )
        return route

    def run(self, *, missing_document_eval: bool = False) -> dict:
        """Führt die Prüfung aus. Nur der Chaos-Test missing_document erlaubt leere Eingaben."""
        t_start = time.time()
        self._reset_stats()
        label = KATALOG_LABELS.get(self.regulatorik, self.regulatorik.upper())
        route = self._resolve_routing()
        if route.requires_local:
            if (
                self.provider != "ollama"
                or self.embedding_provider not in gov_routing.LOCAL_PROVIDERS
            ):
                raise ValueError(
                    "Diese Datenklasse erfordert lokale Verarbeitung für LLM und Embeddings."
                )
            gov_routing.validate_local_endpoint()
        validate_context(self.regulatorik)
        katalog = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        katalog_version = katalog.get("katalog_version", "unbekannt")
        generator = BerichtGenerator(
            institution=self.institution,
            pruefer=f"FinRegAgents v2.0 – {label}",
            regulatorik=self.regulatorik,
            model=self.model,
            katalog_version=katalog_version,
        )
        sections = [
            sec
            for sec in katalog["pruefsektionen"]
            if not self.sektionen_filter or sec["id"] in self.sektionen_filter
        ]
        scope = {(sec["id"], f["id"]) for sec in sections for f in sec["prueffelder"]}
        if not scope or set(self.sektionen_filter or []) - {
            sec["id"] for sec in sections
        }:
            raise ValueError(
                "Keine Prüffelder wurden verarbeitet. Ungültige Sektionsauswahl oder leerer Katalog."
            )
        if len({fid for _, fid in scope}) != sum(
            len(sec["prueffelder"]) for sec in sections
        ):
            raise ValueError("Die Prüffeld-IDs müssen eindeutig sein.")
        if len({s["id"] for s in sections}) != len(sections):
            raise ValueError("Die Sektions-IDs müssen eindeutig sein.")
        self._partial = len(sections) != len(katalog["pruefsektionen"])

        self._log("🚀 FinRegAgents Pipeline v2 gestartet")
        self._log(f"   Regulatorik: {label}")
        self._log(f"   Institut:    {self.institution}")
        self._log(f"   Provider:    {self.provider}")
        self._log(f"   Modell:      {self.model}")
        self._log(f"   Katalog:     {self.catalog_path}")
        self._log("")

        # ── Schritt 1: Ingestion ─────────────────────────────────────────
        self._log("📂 Schritt 1/4: Dokumenten-Ingestion")
        ingestor = GwGIngestor()
        documents = ingestor.ingest_directory(self.input_dir)
        self._log(f"   → {len(documents)} Dokument-Chunks geladen")

        if not documents:
            if not Path(self.input_dir).is_dir():
                raise ValueError(f"Eingabeverzeichnis fehlt: {self.input_dir}")
            if not missing_document_eval:
                raise ValueError(
                    "Keine Dokumente gefunden. Unterordner prüfen "
                    "(pdfs, excel, interviews, screenshots, logs)."
                )
        checkpoint_dir = Path(self.output_dir) / ".checkpoints"
        signature = checkpoint.fingerprint(
            documents,
            input_root=str(Path(self.input_dir).resolve()),
            institution=self.institution,
            catalog=katalog,
            regulatorik=self.regulatorik,
            scope=sorted(scope),
            prompts=[
                SYSTEM_PROMPTS[self.regulatorik],
                SYSTEM_PROMPT_TEMPLATE,
                ADVERSARIAL_SYSTEM_PROMPTS[self.regulatorik],
                ADVERSARIAL_PROMPT_TEMPLATE,
                SKEPTIKER_SYSTEM_PROMPT,
            ],
            model=self.model,
            provider=self.provider,
            embedding=self.embedding_provider,
            embedding_model=self.embedding_model,
            data_class=self.data_class,
            ollama_host=os.getenv("OLLAMA_HOST")
            if "ollama" in {self.provider, self.embedding_provider}
            else None,
            top_k=self.top_k,
            adversarial=self.adversarial,
            skeptiker=self.skeptiker,
            only_konform=self.skeptiker_only_konform,
            filter=self.use_relevance_filter,
            evidence_filter=self.evidence_relevance_filter,
        )
        restored = {}
        if self.resume:
            restored, self.run_token_stats = checkpoint.restore(
                checkpoint_dir, signature, scope
            )
            self._log(f"Fortsetzung mit {len(restored)} gespeicherten Befunden.")

        # ── Schritt 2b: Relevanz-Filter (Feature-Flag) ───────────────────
        if self.use_relevance_filter:
            self._log("\n🔎 Relevanz-Filter aktiviert (Feature-Flag)")
            classifier = EvidenceRelevanceClassifier()
            kept_docs, dropped_docs = classifier.filter_chunks(
                documents, self.regulatorik
            )
            n_filtered = len(dropped_docs)
            n_kept = len(kept_docs)
            self._log(
                f"   → {n_filtered} Chunks gefiltert (context_noise), {n_kept} behalten"
            )

            # Write sampling report (up to 20 random decisions)
            sample_size = min(20, len(dropped_docs) + len(kept_docs))
            all_decisions = []
            for chunk in dropped_docs:
                all_decisions.append(
                    {
                        "node_id": chunk.node_id,
                        "category": chunk.category,
                        "drop_reason": chunk.drop_reason,
                        "text_preview": chunk.text[:120],
                        "kept": False,
                    }
                )
            for doc in kept_docs[:sample_size]:
                if hasattr(doc, "text"):
                    text_preview = doc.text[:120]
                elif hasattr(doc, "get_content"):
                    text_preview = doc.get_content()[:120]
                else:
                    text_preview = str(doc)[:120]
                all_decisions.append(
                    {
                        "node_id": getattr(doc, "doc_id", None) or "unknown",
                        "category": "kept",
                        "drop_reason": None,
                        "text_preview": text_preview,
                        "kept": True,
                    }
                )
            sample = random.sample(all_decisions, min(20, len(all_decisions)))
            sampling_report = {
                "regulatorik": self.regulatorik,
                "total_chunks": len(documents),
                "kept": n_kept,
                "filtered": n_filtered,
                "filter_rate_pct": round(
                    100.0 * n_filtered / max(1, len(documents)), 1
                ),
                "sample": sample,
            }
            out_dir = Path(self.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            sampling_path = out_dir / "relevance_sampling.json"
            sampling_path.write_text(
                json.dumps(sampling_report, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            self._log(f"   → Sampling-Report: {sampling_path}")

            documents = kept_docs
            if not documents:
                raise ValueError(
                    "Keine Dokumente nach dem Relevanzfilter übrig. "
                    "Bitte relevance_sampling.json prüfen."
                )

        agent = None
        if documents and len(restored) < len(scope):
            self._log("Schritt 2/4: Vektorindex aufbauen")
            embedding_args = {}
            if (
                self._api_key
                and self.embedding_provider == self.provider
                and self.provider in {"openai", "gemini"}
            ):
                embedding_args["api_key"] = self._api_key
            embed_model = build_embedding(
                provider=self.embedding_provider,
                model=self.embedding_model,
                **embedding_args,
            )
            index = VectorStoreIndex.from_documents(
                documents,
                embed_model=embed_model,
                show_progress=self.verbose,
                transformations=[SentenceSplitter(id_func=_index_node_id)],
            )
            self._log(f"Schritt 3/4: Prüfung durchführen [{label}]")
            agent = PrueferAgent(
                index=index,
                regulatorik=self.regulatorik,
                provider=self.provider,
                model=self.model,
                top_k=self.top_k,
                adversarial=self.adversarial,
                evidence_relevance_filter=self.evidence_relevance_filter,
                api_key=self._api_key
                if self.provider == self._configured_provider
                else None,
            )
        if self.adversarial:
            self._log("   → Adversarial Prompting Layer aktiviert ⚔️")

        # Skeptiker-Agent optional initialisieren
        skeptiker_agent = None
        if self.skeptiker and agent is not None:
            self._log("   → Skeptiker-Agent aktiviert ⚔️")
            skeptiker_agent = SkeptikerAgent(
                provider=self.provider,
                model=self.model,
                only_konform=self.skeptiker_only_konform,
                api_key=self._api_key
                if self.provider == self._configured_provider
                else None,
            )

        sektionsergebnisse = []
        total_felder = len(scope)
        gepruefte_felder = 0
        review_markierte_felder = 0
        for sektion in sections:
            self._log(f"\n  📌 {sektion['id']}: {sektion['titel']}")
            ergebnis = Sektionsergebnis(
                sektion_id=sektion["id"], titel=sektion["titel"]
            )

            for prueffeld in sektion["prueffelder"]:
                # Lokale Kopie mit Rechtsgrundlagen – keine Mutation des Originals
                feld = {
                    **prueffeld,
                    "rechtsgrundlagen": sektion.get("rechtsgrundlagen", []),
                }
                previous = restored.get((sektion["id"], feld["id"]))
                if previous is not None:
                    ergebnis.befunde.append(previous)
                    gepruefte_felder += 1
                    continue

                self._log(f"    [{feld['id']}] {feld['frage'][:80]}...")
                t0 = time.time()
                if agent is None:
                    befund = Befund(
                        feld["id"],
                        feld["frage"],
                        Bewertung.NICHT_PRUEFBAR,
                        "Keine auswertbaren Dokumente für die Prüfung vorhanden.",
                        schweregrad=feld.get("schweregrad"),
                        review_erforderlich=True,
                        low_confidence_reasons=["NO_DOCUMENTS"],
                    )
                else:
                    befund = agent.pruefe_feld(feld)
                if befund.prueffeld_id != feld["id"]:
                    raise ValueError("Prüffeld und Befund stimmen nicht überein.")
                dauer = time.time() - t0
                self._add_token_usage("pruefer", befund.token_usage)

                status_icon = {
                    "konform": "✅",
                    "teilkonform": "⚠️",
                    "nicht_konform": "🔴",
                    "nicht_prüfbar": "❓",
                    "disputed": "⚖️",
                }.get(befund.bewertung.value, "?")

                conf_str = (
                    f" | Conf: {befund.confidence:.0%} ({befund.confidence_level})"
                )
                review_str = " | 🔍 REVIEW" if befund.review_erforderlich else ""
                self._log(
                    f"       → {status_icon} {befund.bewertung.value.upper()}{conf_str}{review_str} ({dauer:.1f}s)"
                )

                if befund.validierungshinweise:
                    for hint in befund.validierungshinweise:
                        self._log(f"          ⚡ {hint}")

                # Skeptiker-Review (optional)
                if skeptiker_agent:
                    t_sk = time.time()
                    skeptiker_result = skeptiker_agent.reviewe(
                        befund, feld, agent.last_evidence
                    )
                    dauer_sk = time.time() - t_sk
                    if skeptiker_result.status == "failed":
                        self._log(
                            "          Gegenprüfung ausgefallen. Manuelles Review erforderlich."
                        )
                    elif skeptiker_result.status == "skipped":
                        self._log("          Gegenprüfung gemäß Auswahl übersprungen.")
                    elif not skeptiker_result.akzeptiert:
                        empf = skeptiker_result.bewertung_empfehlung
                        self._log(
                            f"          ⚔️  Skeptiker widerspricht!"
                            f" Empfehlung: {empf.value.upper() if empf else '?'}"
                            f" ({len(skeptiker_result.einwaende)} Einwände, {dauer_sk:.1f}s)"
                        )
                    elif skeptiker_result.einwaende:
                        self._log(
                            f"          ⚔️  Skeptiker: akzeptiert, aber"
                            f" {len(skeptiker_result.einwaende)} Hinweis(e) ({dauer_sk:.1f}s)"
                        )
                    befund = merge_befund_skeptiker(befund, skeptiker_result)
                    self._add_token_usage("skeptiker", skeptiker_result.token_usage)

                if not validate_befund(befund).ok:
                    befund.review_erforderlich = True
                    befund.validierungshinweise.append(
                        "Schemaverstoß vor Ausgabe. Manuelle Prüfung erforderlich."
                    )
                self._add_detail_stat(sektion["id"], feld["id"], befund)
                ergebnis.befunde.append(befund)
                gepruefte_felder += 1
                if befund.review_erforderlich:
                    review_markierte_felder += 1
                    if (
                        self.review_budget
                        and review_markierte_felder >= self.review_budget
                        and gepruefte_felder < total_felder
                    ):
                        checkpoint.save(
                            checkpoint_dir,
                            [*sektionsergebnisse, ergebnis],
                            signature,
                            self.run_token_stats,
                            self.review_budget,
                            review_markierte_felder,
                            True,
                        )
                        raise ReviewBudgetExceeded(
                            f"Review-Budget erreicht. {gepruefte_felder}/{total_felder} Felder gespeichert. "
                            f"Fortsetzung mit --resume im selben Ausgabeverzeichnis {self.output_dir}."
                        )

            # Sektions-Eskalation prüfen
            if ergebnis.review_quote >= SEKTION_REVIEW_ESCALATION:
                self._log(
                    f"  ⚠️  Sektion {sektion['id']}: {ergebnis.review_quote:.0%} Review-Quote → Eskalation empfohlen"
                )

            # Disputed-Befunde-Eskalation
            disputed_count = sum(
                1 for b in ergebnis.befunde if b.bewertung.value == "disputed"
            )
            if disputed_count > 0:
                logger.warning(
                    "⚠️  Sektion %s: %d strittige Befunde – manuelle Eskalation empfohlen",
                    sektion["id"],
                    disputed_count,
                )

            sektionsergebnisse.append(ergebnis)

            # Beim Einlesen mehrerer gespeicherter Sektionen den bisherigen Stand nie verkürzen.
            if gepruefte_felder < len(restored):
                continue
            checkpoint.save(
                checkpoint_dir,
                sektionsergebnisse,
                signature,
                self.run_token_stats,
                self.review_budget,
                review_markierte_felder,
                gepruefte_felder < total_felder,
            )

        # ── Schritt 4: Berichte generieren ───────────────────────────────
        self._log("\n📝 Schritt 4/4: Prüfberichte generieren")
        stats_file, costs = self._write_run_stats()
        try:
            gov_paths, generator.gate = self._write_governance_artifacts(
                sektionsergebnisse, costs, katalog_version
            )
        except Exception:
            # Prüfberichte bleiben verfügbar. Ein Fehler darf nie zur Freigabe führen.
            gov_paths = {}
            generator.gate = {
                "passed": False,
                "audit_id": self.run_token_stats["audit_id"],
                "note": "Nicht bewertet – Governance-Prüfung fehlgeschlagen. Keine Freigabe.",
            }
            logger.exception(
                "Governance-Prüfung fehlgeschlagen (Audit %s)",
                generator.gate["audit_id"],
            )
            self._log(generator.gate["note"])
        report_paths = generator.generiere_alle_berichte(
            sektionsergebnisse=sektionsergebnisse,
            output_dir=self.output_dir,
            token_stats=self._token_stats_summary(stats_file, costs),
            stats_file=stats_file,
            verbose=self.verbose_token_details,
        )
        if self.evidence_relevance_filter and agent is not None:
            report_paths["relevance_filter_report"] = (
                self._write_relevance_filter_report(agent)
            )

        report_paths.update(gov_paths)

        # ── Zusammenfassung ──────────────────────────────────────────────
        t_total = time.time() - t_start
        self._log(f"\n{'=' * 60}")
        self._log(f"✅ Prüfung abgeschlossen in {t_total:.0f}s")
        self._log(f"   Regulatorik: {label}")
        self._log(f"   Prüffelder:  {gepruefte_felder}/{total_felder}")
        if self.review_budget is not None:
            self._log(
                f"   Review-Budget: {review_markierte_felder}/{self.review_budget} "
                "(vollständig)"
            )
        self._log("   Berichte:")
        for fmt, pth in report_paths.items():
            self._log(f"     {fmt.upper()}: {pth}")

        return report_paths

    @staticmethod
    def _befund_groundedness(befund) -> float | None:
        """Anteil belegter Claims (corroborated/single_sourced) aus der Provenienz."""
        prov = getattr(befund, "claim_provenance", None) or []
        if not prov:
            return None
        grounded = sum(
            1
            for p in prov
            if getattr(getattr(p, "status", None), "value", "")
            in ("corroborated", "single_sourced")
        )
        return round(grounded / len(prov), 4)

    def _write_governance_artifacts(
        self, sektionsergebnisse: list, costs: dict, katalog_version: str
    ) -> tuple[dict, dict]:
        """Schreibt Decision-Trace, Governance-Summary und (falls Golden vorhanden)
        Eval-/Release-Gate-Ergebnis. Vor der Ausgabe der Prüfberichte."""
        out_dir = Path(self.output_dir)
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")

        # Routing-Entscheidung aus _resolve_routing() wiederverwenden.
        route = self._route or gov_routing.decide_route(
            self.data_class, configured_provider=self._configured_provider
        )
        route_is_local = self.provider in gov_routing.LOCAL_PROVIDERS

        # Append-only Decision-Trace
        trace_path = out_dir / f"decision_trace_{run_id}.jsonl"
        dtrace = gov_trace.DecisionTrace(run_id, trace_path)
        dtrace.run_start(
            regulatorik=self.regulatorik,
            provider=self.provider,
            model=self.model,
            catalog_version=katalog_version,
            data_class=self.data_class,
            agent_version="2.0",
            audit_id=self.run_token_stats["audit_id"],
        )

        actual_befunde: list[dict] = []
        for sektion in sektionsergebnisse:
            for b in getattr(sektion, "befunde", []):
                gnd = self._befund_groundedness(b)
                schema_ok = validate_befund(b).ok
                bew = getattr(
                    getattr(b, "bewertung", None), "value", getattr(b, "bewertung", "?")
                )
                dtrace.prueffeld(
                    prueffeld_id=getattr(b, "prueffeld_id", "?"),
                    sektion_id=getattr(sektion, "sektion_id", "?"),
                    bewertung=bew,
                    confidence=getattr(b, "confidence", 0.0),
                    review_erforderlich=getattr(b, "review_erforderlich", False),
                    groundedness=gnd,
                    model=self.model,
                    routing_reason=route.reason,
                    term_drift_warnings=getattr(b, "term_drift_warnings", []),
                    schema_valid=schema_ok,
                    model_evaluated=b.model_evaluated,
                    review_status=b.review_status,
                    disputed_positions=b.disputed_positions,
                    provenance=[
                        {
                            "id": cp.provenance_id,
                            "chunks": cp.source_chunk_ids,
                            "sources": cp.source_ids,
                            "status": cp.status.value,
                        }
                        for cp in b.claim_provenance
                    ],
                )
                actual_befunde.append(
                    {
                        "prueffeld_id": getattr(b, "prueffeld_id", "?"),
                        "bewertung": bew,
                        "review_erforderlich": getattr(b, "review_erforderlich", False),
                        "confidence": getattr(b, "confidence", 0.0),
                        "groundedness": gnd,
                        "schema_valid": schema_ok,
                    }
                )

        # Kosten inkl. Self-Hosting + CPVCT
        valid_tasks = sum(
            1 for x in actual_befunde if x["bewertung"] != "nicht_prüfbar"
        )
        gov_costs = gov_cost.estimate_run_cost(
            {"nach_agent": self.run_token_stats["nach_agent"]},
            route_is_local=route_is_local,
            valid_tasks=valid_tasks,
        )

        # Eval gegen Golden Dataset (falls vorhanden) + Release-Gate
        eval_result, gate_result = (
            {},
            {"passed": False, "note": "Nicht bewertet – Referenzdatensatz fehlt."},
        )
        golden = gov_eval.load_golden(self.regulatorik)
        if golden:
            eval_result = gov_eval.evaluate(actual_befunde, golden)
            gate_result = gov_eval.release_gate(eval_result)
            if (
                self._partial
                or eval_result.get("missing")
                or not eval_result.get("cases")
            ):
                gate_result.update(
                    passed=False,
                    note="Nicht bewertet – Prüfumfang oder Referenzvergleich unvollständig.",
                )
            elif any(
                not b.model_evaluated
                or b.review_status == "failed"
                or b.review_erforderlich
                for s in sektionsergebnisse
                for b in s.befunde
            ):
                gate_result.update(
                    passed=False,
                    note="Gesperrt – offene Reviews oder unvollständige Modellprüfung.",
                )
            elif golden.regulatorik != self.regulatorik or golden.origin == "seed":
                gate_result.update(
                    passed=False, note="Keine passende fachlich freigegebene Referenz."
                )

        gate_result["audit_id"] = self.run_token_stats["audit_id"]
        metrics = {"valid_tasks": valid_tasks, "befunde": len(actual_befunde)}
        dtrace.run_end(
            status="ok" if gate_result["passed"] else "not_released",
            cost=gov_costs,
            metrics=metrics,
        )

        # Monitoring-Summary für das Dashboard
        summary = gov_monitoring.build_run_summary(
            run_id=run_id,
            regulatorik=self.regulatorik,
            provider=self.provider,
            model=self.model,
            catalog_version=katalog_version,
            sektionsergebnisse=sektionsergebnisse,
            cost=gov_costs,
            route={
                "data_class": self.data_class,
                "configured_provider": self._configured_provider,
                "embedding_provider": self.embedding_provider,
                "effective_provider": self.provider,
                "requires_local": route.requires_local,
                "enforced": self._route_enforced,
                "is_local": route_is_local,
                "reason": route.reason,
            },
            eval_result=eval_result,
            gate_result=gate_result,
        )
        summary["audit_id"] = self.run_token_stats["audit_id"]
        summary["institution_id"] = hashlib.sha256(
            self.institution.encode()
        ).hexdigest()
        summary_path = gov_monitoring.write_run_summary(summary, out_dir)

        self._log(
            f"   🛡️  Governance: Trace + Summary geschrieben (run {run_id}); "
            f"Routing → {self.provider} (lokal={route_is_local}, "
            f"erzwungen={self._route_enforced})"
            + (
                f"; Release-Gate: {'PASS' if gate_result.get('passed') else 'BLOCKED'}"
                if gate_result
                else ""
            )
        )
        return {
            "decision_trace": str(trace_path),
            "governance_summary": summary_path,
        }, gate_result

    def _write_relevance_filter_report(self, agent: PrueferAgent) -> str:
        out_dir = Path(self.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "relevance_filter_samples.json"
        drops = list(agent.relevance_filter_drops)
        sample = random.sample(drops, k=min(20, len(drops))) if drops else []
        payload = {
            "enabled": True,
            "stats": dict(agent.relevance_filter_stats),
            "sample_size": len(sample),
            "dropped_samples": sample,
            "klassifikation": [
                "regulatory_requirement",
                "control_evidence",
                "context_noise",
            ],
            "drop_reasons": [
                "NO_REG_REF",
                "MARKETING_PHRASE",
                "NON_CONTROL_CONTEXT",
            ],
        }
        out_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return str(out_path)

    def _add_token_usage(self, agent_name: str, usage: dict):
        input_tokens = int((usage or {}).get("input", 0))
        output_tokens = int((usage or {}).get("output", 0))
        total_tokens = int((usage or {}).get("total", input_tokens + output_tokens))

        agent_bucket = self.run_token_stats["nach_agent"].setdefault(
            agent_name, {"input": 0, "output": 0, "total": 0}
        )
        agent_bucket["input"] += input_tokens
        agent_bucket["output"] += output_tokens
        agent_bucket["total"] += total_tokens
        self.run_token_stats["gesamt"]["input"] += input_tokens
        self.run_token_stats["gesamt"]["output"] += output_tokens
        self.run_token_stats["gesamt"]["total"] += total_tokens

    def _add_detail_stat(self, sektion_id: str, prueffeld_id: str, befund):
        self.run_token_stats["details"].append(
            {
                "sektion": sektion_id,
                "prueffeld": prueffeld_id,
                "confidence": befund.confidence,
                "confidence_level": befund.confidence_level,
                "review_erforderlich": befund.review_erforderlich,
                "token_usage": befund.token_usage,
                "confidence_guards": befund.confidence_guards,
            }
        )

    def _estimate_costs(self) -> dict:
        # V1-Schätzung: konservatives Dummy-Pricing pro 1k Tokens.
        pricing = {
            "pruefer": {"input_per_1k": 0.003, "output_per_1k": 0.015},
            "skeptiker": {"input_per_1k": 0.003, "output_per_1k": 0.015},
            "currency": "USD",
        }
        details = {}
        total_cost = 0.0
        for agent_name, usage in self.run_token_stats["nach_agent"].items():
            rates = pricing.get(agent_name, pricing["pruefer"])
            in_cost = (usage["input"] / 1000.0) * rates["input_per_1k"]
            out_cost = (usage["output"] / 1000.0) * rates["output_per_1k"]
            agent_cost = round(in_cost + out_cost, 6)
            details[agent_name] = {
                "input_cost": round(in_cost, 6),
                "output_cost": round(out_cost, 6),
                "total_cost": agent_cost,
            }
            total_cost += agent_cost
        return {
            "currency": pricing["currency"],
            "total_cost": round(total_cost, 6),
            "nach_agent": details,
            "pricing_timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def _write_run_stats(self) -> tuple[str, dict]:
        out_dir = Path(self.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stats_path = out_dir / "run_stats.json"
        costs = self._estimate_costs()
        payload = {
            "token_stats": {
                "version": self.run_token_stats["version"],
                "gesamt": self.run_token_stats["gesamt"],
                "nach_agent": self.run_token_stats["nach_agent"],
            },
            "kosten_schaetzung": costs,
            "stats_file": str(stats_path),
        }
        if self.verbose_token_details:
            payload["details"] = self.run_token_stats["details"]

        stats_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return str(stats_path), costs

    def _token_stats_summary(self, stats_file: str, costs: dict) -> dict:
        return {
            "version": self.run_token_stats["version"],
            "gesamt": self.run_token_stats["gesamt"],
            "nach_agent": self.run_token_stats["nach_agent"],
            "kosten_schaetzung": {
                "currency": costs["currency"],
                "total_cost": costs["total_cost"],
                "pricing_timestamp": costs["pricing_timestamp"],
            },
            "stats_file": stats_file,
        }

    def _log(self, msg: str):
        if self.verbose:
            print(msg)


# Rückwärtskompatibilität
GwGAuditPipeline = AuditPipeline


# ------------------------------------------------------------------ #
# CLI
# ------------------------------------------------------------------ #
def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s – %(message)s",
        datefmt="%H:%M:%S",
    )
    parser = argparse.ArgumentParser(
        description="FinRegAgents v2 – Multi-Regulatorik Audit-Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Regulatorik-Optionen: gwg, dora, marisk, wphg, amlr, micar, macomp, kwg_crr

Beispiele:
  python pipeline.py --input ./docs --institution "Musterbank AG" --regulatorik gwg
  python pipeline.py --input ./docs --regulatorik dora --sektionen D01 D04
  python pipeline.py --input ./docs --regulatorik marisk
  python pipeline.py --input ./docs --regulatorik wphg --data-class public --provider anthropic --model claude-opus-4-5
  python pipeline.py --input ./docs --regulatorik gwg --adversarial
  python pipeline.py --input ./docs --regulatorik gwg --adversarial --skeptiker
  python pipeline.py --input ./docs --regulatorik wphg --data-class public --provider openai --model gpt-4o
  python pipeline.py --input ./docs --regulatorik gwg --data-class public --provider gemini --model gemini-2.5-pro
  python pipeline.py --input ./docs --regulatorik gwg --provider ollama --model llama3.3
  python pipeline.py --input ./docs --regulatorik gwg --data-class public --provider mistral --embedding-provider mistral
        """,
    )
    parser.add_argument(
        "--input", required=True, help="Verzeichnis mit Prüfungsdokumenten"
    )
    parser.add_argument(
        "--institution", default="Prüfinstitut", help="Name des Instituts"
    )
    parser.add_argument(
        "--regulatorik",
        default="gwg",
        choices=list(KATALOG_REGISTRY.keys()),
        help="Zu prüfende Regulatorik",
    )
    parser.add_argument(
        "--output", default="./reports/output", help="Ausgabeverzeichnis"
    )
    parser.add_argument(
        "--catalog", default=None, help="Eigener Katalog (überschreibt --regulatorik)"
    )
    parser.add_argument(
        "--provider",
        default="ollama",
        choices=list_providers(),
        help=(
            f"LLM-Provider (Default: ollama). Verfügbar: {', '.join(list_providers())}"
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Modellname (Default: Provider-spezifisch, z.B. claude-sonnet-4-6 / gpt-4o / gemini-2.5-pro)",
    )
    parser.add_argument(
        "--embedding-provider",
        default=None,
        dest="embedding_provider",
        choices=list_embedding_providers() + [None],
        help=(
            "Embedding-Provider (Default: fastembed). "
            f"Verfügbar: {', '.join(list_embedding_providers())}"
        ),
    )
    parser.add_argument(
        "--embedding-model",
        default=None,
        dest="embedding_model",
        help="Embedding-Modellname (Default: Provider-spezifisch)",
    )
    parser.add_argument(
        "--sektionen", nargs="*", help="Nur diese Sektionen prüfen (z.B. S01 S02)"
    )
    parser.add_argument("--top-k", type=int, default=8, help="RAG-Chunks pro Prüffrage")
    parser.add_argument(
        "--review-budget",
        type=int,
        default=None,
        help="Stoppt den Lauf nach N review-markierten Befunden und schreibt einen Checkpoint.",
    )
    parser.add_argument(
        "--evidence-relevance-filter",
        action="store_true",
        default=False,
        help="Aktiviert Spike-Preprocessor: klassifiziert Chunks und droppt context_noise.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Ausführliche Token-Detailstatistik in Reports und run_stats.json",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        default=False,
        help="Unterdrückt Fortschrittsausgabe auf der Konsole",
    )
    parser.add_argument(
        "--skeptiker",
        action="store_true",
        default=False,
        help="Skeptiker-Agent aktivieren (adversariales Review)",
    )
    parser.add_argument(
        "--skeptiker-only-konform",
        action="store_true",
        default=False,
        help="Skeptiker nur für 'konform'-Ratings aktivieren",
    )
    parser.add_argument(
        "--adversarial",
        action="store_true",
        default=False,
        help="Adversarial Prompting Layer: zweiter LLM-Pass mit umgekehrtem "
        "System-Prompt auf gleicher Evidenz. Große Abweichung → "
        "Confidence-Penalty + Review-Markierung.",
    )
    parser.add_argument(
        "--local-embeddings",
        action="store_true",
        default=False,
        help="Lokale Embeddings (FastEmbed, kein OpenAI-Key nötig). "
        "Wird automatisch aktiviert wenn OPENAI_API_KEY fehlt.",
    )
    parser.add_argument(
        "--data-class",
        default="confidential",
        choices=["customer", "confidential", "internal", "public", "catalog"],
        dest="data_class",
        help="Datenklasse der ingestierten Dokumente (Routing nach Datenhoheit). "
        "Vertrauliche Klassen verlangen lokale Verarbeitung.",
    )
    parser.add_argument(
        "--enforce-routing",
        action="store_true",
        help="Veraltet. Routing nach Datenklasse ist immer aktiv.",
    )
    parser.add_argument(
        "--relevance-filter",
        action="store_true",
        default=False,
        dest="relevance_filter",
        help="Relevanz-Filter aktivieren: context_noise Chunks werden vor "
        "LLM-Auswertung herausgefiltert. Schreibt relevance_sampling.json.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Setzt eine pausierte Prüfung fort (liest den letzten Checkpoint und übernimmt alle gespeicherten Befunde).",
    )
    args = parser.parse_args()

    pipeline = AuditPipeline(
        input_dir=args.input,
        institution=args.institution,
        regulatorik=args.regulatorik,
        catalog_path=args.catalog,
        output_dir=args.output,
        provider=args.provider,
        model=args.model,
        embedding_provider=args.embedding_provider,
        embedding_model=args.embedding_model,
        sektionen_filter=args.sektionen,
        top_k=args.top_k,
        verbose=not args.quiet,
        verbose_token_details=args.verbose,
        review_budget=args.review_budget,
        evidence_relevance_filter=args.evidence_relevance_filter,
        skeptiker=args.skeptiker,
        skeptiker_only_konform=args.skeptiker_only_konform,
        adversarial=args.adversarial,
        use_relevance_filter=args.relevance_filter,
        resume=args.resume,
        local_embeddings=args.local_embeddings,
        data_class=args.data_class,
    )
    try:
        pipeline.run()
    except ReviewBudgetExceeded as exc:
        print(f"\n⏸️  {exc}")
        sys.exit(2)
    except ValueError as exc:
        parser.exit(1, f"Prüfung abgebrochen: {exc}\n")


if __name__ == "__main__":
    main()

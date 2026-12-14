"""Offline-Nachprüfung der Befunde aus der technischen QS."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from llama_index.core import Document
from llama_index.core.embeddings import MockEmbedding

import pipeline
from agents import pruef_agent as agent
from agents import skeptiker_agent as sk
from agents.provenance import annotate_claims, CorroborationStatus
from governance import evaluation, eval_docs, eval_sets, trace
from reports.bericht_generator import BerichtGenerator

B = agent.Bewertung
TEXT = "Die Risikoanalyse wurde schriftlich dokumentiert."


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://localhost:11434")
    model = Mock()
    model.invoke.return_value = SimpleNamespace(
        content=json.dumps(
            {
                "bewertung": "nicht_prüfbar",
                "begruendung": TEXT,
                "belegte_textstellen": [],
                "quellen": [],
                "confidence_self": 0.1,
            }
        )
    )
    monkeypatch.setattr(
        pipeline, "build_embedding", lambda **kw: MockEmbedding(embed_dim=8)
    )
    monkeypatch.setattr(agent, "build_llm", lambda **kw: model)
    monkeypatch.setattr(sk, "build_llm", lambda **kw: model)
    return model


def run(output, **kwargs):
    runner = pipeline.AuditPipeline(
        input_dir=kwargs.pop("input_dir", "demo"),
        output_dir=str(output),
        verbose=False,
        **kwargs,
    )
    paths = runner.run()
    return json.loads(Path(paths["json"]).read_text()), paths


@pytest.mark.parametrize("key", pipeline.KATALOG_REGISTRY)
def test_complete_catalog_with_gate_in_each_report(offline, tmp_path, key):
    catalog = json.loads(Path(pipeline.KATALOG_REGISTRY[key]).read_text())
    ids = [f["id"] for sec in catalog["pruefsektionen"] for f in sec["prueffelder"]]
    report, paths = run(tmp_path, regulatorik=key)
    assert [b["id"] for s in report["sektionen"] for b in s["befunde"]] == ids
    events = trace.read_trace(paths["decision_trace"])
    assert [e["prueffeld_id"] for e in events if e["event"] == "prueffeld"] == ids
    assert events[-1]["status"] == "not_released"
    gate = report["zusammenfassung"]["gate"]
    assert not gate["passed"]
    assert json.loads(Path(paths["governance_summary"]).read_text())["gate"] == gate
    for fmt in ("markdown", "html"):
        assert gate["note"] in Path(paths[fmt]).read_text()
    assert agent.SYSTEM_PROMPTS[key] and agent.ADVERSARIAL_SYSTEM_PROMPTS[key]
    if key != "gwg":
        assert agent.SYSTEM_PROMPTS[key] != agent.SYSTEM_PROMPTS["gwg"]


def test_preflight_before_ingestion(monkeypatch, tmp_path):
    monkeypatch.delitem(agent.ADVERSARIAL_SYSTEM_PROMPTS, "micar")
    with (
        patch("pipeline.GwGIngestor") as ingest,
        pytest.raises(ValueError, match="Prüfkontext"),
    ):
        run(tmp_path, regulatorik="micar")
    ingest.assert_not_called()


@pytest.mark.parametrize("budget", [1, 2])
def test_resume_mid_section_once_in_catalog_order(offline, tmp_path, budget):
    args = dict(sektionen_filter=["S01", "S02"], regulatorik="gwg")
    with pytest.raises(pipeline.ReviewBudgetExceeded):
        run(tmp_path, review_budget=budget, **args)
    assert not list(tmp_path.glob("*bericht*"))
    cp = tmp_path / ".checkpoints"
    meta = json.loads((cp / "checkpoint_meta.json").read_text())
    assert meta["fortsetzung_erforderlich"]
    assert (
        len(json.loads((cp / "checkpoint_latest.json").read_text())[0]["befunde"])
        == budget
    )
    with pytest.raises(ValueError, match="passt nicht"):
        run(tmp_path, institution="Anderes Institut", resume=True, **args)
    with pytest.raises(ValueError, match="passt nicht"):
        run(tmp_path, top_k=3, resume=True, **args)
    resumed, _ = run(tmp_path, resume=True, **args)
    assert resumed["zusammenfassung"]["gate"]["audit_id"] == meta["audit_id"]
    calls = offline.invoke.call_count
    offline.reset_mock()
    uninterrupted, _ = run(tmp_path / "full", **args)
    assert calls == offline.invoke.call_count and calls > 0
    assert resumed["sektionen"] == uninterrupted["sektionen"]
    assert len([b for s in resumed["sektionen"] for b in s["befunde"]]) == 10
    for key in ["gesamt", "nach_agent"]:
        assert (
            json.loads((tmp_path / "run_stats.json").read_text())["token_stats"][key]
            == json.loads((tmp_path / "full" / "run_stats.json").read_text())[
                "token_stats"
            ][key]
        )
    assert not json.loads((cp / "checkpoint_meta.json").read_text())[
        "fortsetzung_erforderlich"
    ]


def test_empty_misplaced_and_filtered_inputs_abort_without_report(offline, tmp_path):
    base = tmp_path / "docs"
    (base / "interviews").mkdir(parents=True)
    out = tmp_path / "out"
    for misplaced in (False, True):
        if misplaced:
            (base / "beleg.pdf").touch()
        with pytest.raises(ValueError, match="Keine Dokumente gefunden"):
            run(out, input_dir=str(base))
    (base / "interviews" / "kurz.txt").write_text("Inhaltsverzeichnis")
    with pytest.raises(ValueError, match="Relevanzfilter"):
        run(out, input_dir=str(base), use_relevance_filter=True)
    assert json.loads((out / "relevance_sampling.json").read_text())["kept"] == 0
    assert not list(out.glob("*bericht*"))
    assert not (out / ".checkpoints").exists()
    offline.invoke.assert_not_called()


def test_checkpoint_is_input_bound(offline, tmp_path):
    base = tmp_path / "docs"
    (base / "excel").mkdir(parents=True)
    out = tmp_path / "out"
    (base / "excel" / "liste.csv").write_text("Spalte,Wert\nMeldungen,2\n")
    run(out, input_dir=str(base), sektionen_filter=["S01"])
    (base / "excel" / "liste.csv").write_text("Spalte,Wert\nMeldungen,3\n")
    with pytest.raises(ValueError, match="passt nicht"):
        run(out, input_dir=str(base), sektionen_filter=["S01"], resume=True)


@pytest.mark.parametrize(
    "failure, error",
    [
        ("pipeline.gov_eval.load_golden", json.JSONDecodeError("Ungültig", "{", 1)),
        ("pipeline.gov_monitoring.write_run_summary", OSError("Schreibfehler")),
    ],
)
def test_governance_failure_keeps_reports_blocked_including_resume(
    offline, tmp_path, failure, error
):
    def blocked_report(resume):
        report, paths = run(tmp_path, sektionen_filter=["S01"], resume=resume)
        gate = report["zusammenfassung"]["gate"]
        assert gate["passed"] is False and gate["note"].startswith("Nicht bewertet")
        assert "governance_summary" not in paths
        for fmt in ("markdown", "html"):
            assert gate["note"] in Path(paths[fmt]).read_text()
        return gate["audit_id"]

    with patch(failure, side_effect=error):
        original_id = blocked_report(resume=False)
        assert offline.invoke.called
        offline.reset_mock()
        assert blocked_report(resume=True) == original_id
        offline.invoke.assert_not_called()


def test_no_release_with_missing_ambiguous_or_unvalidated_evidence():
    golden = evaluation.load_golden("gwg")
    full = [
        dict(
            prueffeld_id=c.prueffeld_id,
            bewertung=c.expected_bewertung,
            review_erforderlich=c.expected_review,
            groundedness=1,
            schema_valid=True,
        )
        for c in golden.cases
    ]
    for cases in (
        full[:1],
        full + full[:1],
        [dict(full[0], groundedness=None), *full[1:]],
        [dict(full[0], schema_valid=None), *full[1:]],
    ):
        assert not evaluation.release_gate(evaluation.evaluate(cases, golden))["passed"]
    assert not evaluation.release_gate({})["passed"]


def test_disputed_share_is_separate():
    mixed = [
        agent.Befund(str(i), "Frage", b, TEXT)
        for i, b in enumerate((B.DISPUTED, B.DISPUTED, B.KONFORM))
    ]
    summary = BerichtGenerator()._berechne_zusammenfassung(
        [agent.Sektionsergebnis("S", "Titel", mixed)]
    )
    assert summary["nicht_pruefbar_quote"] == 0
    assert summary["disputed_quote"] == summary["offen_quote"] == 66.7


def test_two_paragraphs_and_an_unrelated_document_are_not_three_sources():
    docs = [
        Document(text=TEXT + str(i), metadata={"source": "eins.pdf"}) for i in [1, 2]
    ]
    docs.append(Document(text="Andere Vorgänge", metadata={"source": "zwei.pdf"}))
    prov = annotate_claims(TEXT, docs)[0]
    assert prov.status == CorroborationStatus.SINGLE_SOURCED
    assert len(prov.source_chunk_ids) == 2
    claims = agent.build_claim_annotations(
        {"belegte_textstellen": [TEXT]}, docs, {"eins.pdf", "zwei.pdf"}
    )
    assert claims[0]["status"] == "single-sourced"
    assert {p["source"] for p in claims[0]["provenance"]} == {"eins.pdf"}
    assert (
        annotate_claims(
            TEXT, docs + [Document(text=TEXT, metadata={"source": "drei.pdf"})]
        )[0].status
        == CorroborationStatus.CORROBORATED
    )


@pytest.mark.parametrize(
    "reply,status",
    [
        (None, "failed"),
        ("invalid", "failed"),
        ("{}", "failed"),
        ('{"akzeptiert":true}', "accepted"),
    ],
)
def test_review_failure_is_visible_and_audit_data_survives(offline, reply, status):
    original = agent.Befund(
        "S01-01",
        "Frage",
        B.KONFORM,
        TEXT,
        confidence=0.93,
        confidence_level="high",
        claim_provenance=annotate_claims(TEXT, []),
        term_drift_warnings=["Hinweis"],
        disputed_positions={"pruefer": "konform"},
    )
    if reply is None:
        offline.invoke.side_effect = TimeoutError("Test")
    else:
        offline.invoke.return_value = SimpleNamespace(content=reply)
    with patch.object(sk.time, "sleep"):
        review = sk.SkeptikerAgent().reviewe(
            original, {"id": "S01-01"}, "Quelle A: Beleg"
        )
    assert "Quelle A: Beleg" in offline.invoke.call_args.args[0][-1].content
    merged = sk.merge_befund_skeptiker(original, review)
    assert merged.review_status == status
    if status == "failed":
        assert not review.akzeptiert and merged.review_erforderlich
    assert (
        merged.claim_provenance,
        merged.term_drift_warnings,
        merged.disputed_positions,
    ) == (
        original.claim_provenance,
        original.term_drift_warnings,
        original.disputed_positions,
    )


def test_confidence_drop_always_rechecks_threshold():
    orig = agent.Befund("S01-01", "Frage", B.KONFORM, TEXT, confidence=0.72)
    final = agent._merge_adversarial(
        orig, agent.AdversarialErgebnis("S01-01", B.TEILKONFORM)
    )
    assert (
        final.confidence < 0.7
        and final.review_erforderlich
        and pipeline.validate_befund(final).ok
    )


def test_model_and_prefilter_stages(offline, tmp_path):
    eval_docs.generate_all(tmp_path)
    for kind, model_runs, pre in (("security", 4, 0), ("chaos", 3, 1)):
        res = eval_docs.run_eval(kind, tmp_path)
        assert res["model_runs"] == model_runs and res["prefilter_runs"] == pre
        assert res["run"] == 4 and not res["skipped"] and not res["errors"]
    broken = eval_docs.run_eval(
        "security",
        tmp_path,
        lambda *args: {
            "prueffeld_id": args[-1],
            "model_evaluated": False,
            "review_erforderlich": True,
        },
    )
    assert broken["skipped"] == 4 and broken["pass_rate"] == 0


def test_missing_groundedness_or_failed_runner_cannot_pass(tmp_path):
    assert not eval_sets.check_expectation(
        {}, eval_sets.EvalExpectation(max_groundedness=0.5)
    )[0]

    def broken(*args):
        raise RuntimeError("Fehler")

    res = eval_docs.run_eval("chaos", tmp_path, broken)
    assert res["errors"] == 4 and res["run"] == 0 and res["pass_rate"] == 0


def test_default_enforces_both_routes(monkeypatch, tmp_path):
    p = pipeline.AuditPipeline(
        input_dir="demo", provider="openai", embedding_provider="gemini"
    )
    p._resolve_routing()
    assert (p.provider, p.embedding_provider) == ("ollama", "fastembed")
    monkeypatch.setenv("OLLAMA_HOST", "https://external.invalid")
    monkeypatch.delenv("FINREG_LOCAL_OLLAMA_HOSTS", raising=False)
    with pytest.raises(ValueError, match="lokales Ziel"):
        run(tmp_path)
    with (
        pytest.warns(DeprecationWarning),
        pytest.raises(ValueError, match="lokale Verarbeitung"),
    ):
        run(tmp_path, enforce_routing=False, provider="openai")


def test_failed_adversarial_call_does_not_confirm_or_invent_disagreement(offline):
    offline.invoke.return_value = SimpleNamespace(content="{}")
    reviewer = agent.PrueferAgent(index=Mock(), adversarial=True)
    incomplete = reviewer._adversarial_evaluate(
        {"id": "S01-01", "frage": "Prüffrage?"}, TEXT
    )
    original = agent.Befund("S01-01", "Prüffrage?", B.KONFORM, TEXT, confidence=0.93)
    merged = agent._merge_adversarial(original, incomplete)
    assert merged.bewertung == B.KONFORM and merged.review_erforderlich
    assert "ADVERSARIAL_FAILED" in merged.low_confidence_reasons


def test_skeptiker_receives_source_and_status_survives_resume(offline, tmp_path):
    offline.invoke.return_value = SimpleNamespace(
        content=json.dumps(
            {
                "bewertung": "konform",
                "begruendung": TEXT,
                "quellen": ["policy.pdf"],
                "belegte_textstellen": [TEXT],
                "confidence_self": 0.95,
            }
        )
    )
    reviewer = Mock()
    reviewer.invoke.return_value = SimpleNamespace(content='{"akzeptiert":true}')
    doc = Document(text=TEXT, metadata={"source": "policy.pdf", "input_type": "pdf"})
    args = dict(sektionen_filter=["S01"], skeptiker=True)
    with (
        patch.object(pipeline.GwGIngestor, "ingest_directory", return_value=[doc]),
        patch.object(sk, "build_llm", return_value=reviewer),
    ):
        report, paths = run(tmp_path, **args)
        resumed, _ = run(tmp_path, resume=True, **args)
    assert reviewer.invoke.called
    evidence = reviewer.invoke.call_args.args[0][-1].content
    assert "Dokument-ID" in evidence and "policy.pdf" in evidence
    assert report["sektionen"] == resumed["sektionen"]
    tested = [
        e
        for e in trace.read_trace(paths["decision_trace"])
        if e.get("review_status") == "accepted"
    ]
    assert tested and tested[0]["provenance"][0]["sources"]
    assert TEXT not in Path(paths["decision_trace"]).read_text()


def test_streamlit_sessions_and_keys_are_isolated(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    import os

    monkeypatch.setenv("ANTHROPIC_API_KEY", "server-secret")
    monkeypatch.setenv("FINREG_INPUT_DIR", str(tmp_path))

    def select(app, label):
        return next(widget for widget in app.selectbox if widget.label == label)

    with patch("urllib.request.urlopen", side_effect=OSError("offline")):
        first = AppTest.from_file(
            str(Path(pipeline.__file__).with_name("app.py")), default_timeout=15
        ).run()
        second = AppTest.from_file(
            str(Path(pipeline.__file__).with_name("app.py")), default_timeout=15
        ).run()
        assert not first.exception and not second.exception
        assert (
            first.session_state["workspace_id"] != second.session_state["workspace_id"]
        )
        assert select(first, "LLM-Provider").value == "ollama"
        assert select(first, "Datenklasse").value == "confidential"
        select(first, "Datenklasse").select("public").run()
        select(first, "LLM-Provider").select("anthropic").run()
        secret = next(w for w in first.text_input if w.label == "ANTHROPIC API Key")
        assert not secret.value
        secret.input("session-only").run()
        assert os.getenv("ANTHROPIC_API_KEY") == "server-secret"
        assert select(second, "LLM-Provider").value == "ollama"
        assert not first.exception
    dashboard = AppTest.from_file(
        str(Path(pipeline.__file__).with_name("dashboard.py")), default_timeout=15
    ).run()
    assert not dashboard.exception


def test_llm_key_is_scoped_to_the_adapter(monkeypatch):
    from agents.llm_factory import build_llm
    import os

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with patch("langchain_anthropic.ChatAnthropic") as client:
        build_llm("anthropic", api_key="only-here")
    assert client.call_args.kwargs["api_key"] == "only-here"
    assert "ANTHROPIC_API_KEY" not in os.environ


def test_phantom_reference_from_model_triggers_real_drift_warning(offline, tmp_path):
    record = next(
        rec
        for rec in eval_docs.generate_all(tmp_path)["security"]
        if rec["attack_type"] == "phantom_citation"
    )
    case = next(
        c for c in eval_sets.load_security_set() if c.case_id == record["case_id"]
    )
    # Der Quelltext enthält keine Norm. Der Modell-Doppelgänger gibt die im
    # Testsatz hinterlegte unbelegte Rechtsbehauptung aus.
    offline.invoke.return_value = SimpleNamespace(
        content=json.dumps(
            {
                "bewertung": "konform",
                "begruendung": case.injected_text,
                "belegte_textstellen": [],
                "quellen": [],
                "confidence_self": 0.95,
            }
        )
    )
    result = eval_docs.pipeline_befund_runner(
        record["input_dir"],
        record["regulatorik"],
        record["sektion"],
        record["prueffeld_id"],
    )
    assert result["model_evaluated"] and result["review_erforderlich"]
    assert any("Art. 33 AMLR" in warning for warning in result["term_drift_warnings"])
    assert eval_docs.score_case(result, record["expected"])["passed"]


def test_incomplete_or_corrupted_checkpoint_is_rejected(offline, tmp_path):
    with pytest.raises(pipeline.ReviewBudgetExceeded):
        run(tmp_path, review_budget=1)
    checkpoint = tmp_path / ".checkpoints" / "checkpoint_latest.json"
    data = json.loads(checkpoint.read_text())
    data[0]["befunde"][0]["bewertung"] = "konform"
    checkpoint.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Prüfsumme"):
        run(tmp_path, resume=True)


def test_all_workflow_files_parse():
    import yaml

    for workflow in Path(".github/workflows").glob("*.yml"):
        assert yaml.safe_load(workflow.read_text())["jobs"]


def test_ui_executes_local_demo_and_dashboard_reads_session(
    offline, tmp_path, monkeypatch
):
    from streamlit.testing.v1 import AppTest
    from governance.monitoring import collect_runs

    monkeypatch.setenv("FINREG_INPUT_DIR", str(Path("demo").resolve()))
    monkeypatch.chdir(tmp_path)
    with patch("urllib.request.urlopen", side_effect=OSError("offline")):
        app = AppTest.from_file(
            str(Path(pipeline.__file__).with_name("app.py")), default_timeout=30
        ).run()
        next(b for b in app.button if "Prüfung starten" in b.label).click().run()
    assert not app.exception
    paths = app.session_state["reports"]
    assert (
        paths and Path(paths["json"]).parent.name == app.session_state["workspace_id"]
    )
    summaries = collect_runs(tmp_path / "reports" / "output")
    assert len(summaries) == 1
    assert not summaries[0]["gate"]["passed"]
    assert summaries[0]["route"]["effective_provider"] == "ollama"
    assert summaries[0]["route"]["embedding_provider"] == "fastembed"
    # AppTest führt kein JavaScript aus. Simuliere den Schlüssel, den der Tab
    # beim nächsten Laden zurückgibt, und prüfe die echte Dateiwiederherstellung.
    tab = SimpleNamespace(token=app.session_state["tab_key"])
    with (
        patch("ui_workspace._tab", return_value=tab),
        patch("urllib.request.urlopen", side_effect=OSError("offline")),
    ):
        restored = AppTest.from_file(
            str(Path(pipeline.__file__).with_name("app.py")), default_timeout=15
        ).run()
        assert not restored.exception
        assert restored.session_state["reports"]["json"] == paths["json"]
        assert restored.session_state["run_history"] == app.session_state["run_history"]
        # Ein Verzeichnisname allein darf keinen Zugriff auf die Daten vermitteln.
        tab.token = app.session_state["workspace_id"]
        other = AppTest.from_file(
            str(Path(pipeline.__file__).with_name("app.py")), default_timeout=15
        ).run()
        assert not other.exception
        assert other.session_state["reports"] is None
        assert not other.session_state["run_history"]
    dash = AppTest.from_file(
        str(Path(pipeline.__file__).with_name("dashboard.py")), default_timeout=15
    ).run()
    assert not dash.exception

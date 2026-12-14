import streamlit as st
import os
import json
from governance.routing import decide_route, ollama_endpoint, validate_local_endpoint
import logging
import csv
import io
import importlib.util
from pathlib import Path
from datetime import datetime
from pipeline import AuditPipeline, KATALOG_REGISTRY, KATALOG_LABELS
from ui_drift import build_befund_index, build_drift_rows
from ui_security import UPLOAD_EXTENSIONS, safe_csv_cell, validate_uploads
from ui_workspace import prepare_uploads, workspace_id
from agents.llm_factory import list_providers, default_model

logger = logging.getLogger(__name__)

# --- Streamlit config ---
st.set_page_config(
    page_title="FinRegAgents v2.4",
    page_icon="🏦",
    layout="wide",
)


# --- Constants & State ---
def list_ollama_models(host: str) -> list[str]:
    """Liest die im lokalen/Remote-Ollama installierten Modelle (/api/tags).

    Damit erscheinen tatsächlich vorhandene Modelle (z. B. gemma4:e2b) in der UI-Auswahl,
    statt nur des Defaults. Gibt [] zurück, wenn Ollama nicht erreichbar ist.
    """
    import urllib.request

    try:
        url = host.rstrip("/") + "/api/tags"
        with urllib.request.urlopen(url, timeout=2) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return sorted(m["name"] for m in data.get("models", []) if m.get("name"))
    except Exception:
        return []


def init_session_state():
    if "logs" not in st.session_state:
        st.session_state.logs = []
    if "reports" not in st.session_state:
        st.session_state.reports = None
    if "input_dir" not in st.session_state:
        st.session_state.input_dir = ""
    if "review_actions" not in st.session_state:
        st.session_state.review_actions = {}
    if "reprompt_notes" not in st.session_state:
        st.session_state.reprompt_notes = {}
    if "previous_run_stats" not in st.session_state:
        st.session_state.previous_run_stats = None
    if "run_history" not in st.session_state:
        st.session_state.run_history = []
    if "loaded_review_runs" not in st.session_state:
        st.session_state.loaded_review_runs = set()


init_session_state()
OUTPUT_DIR = Path("./reports/output") / workspace_id()


def _inject_design_system():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

        :root {
            --fg-title: #0f172a;
            --fg-body: #1e293b;
            --brand-ink: #0b3954;
            --brand-accent: #1f6f8b;
            --brand-soft: #e8f2f6;
            --panel: #f8fafc;
            --line: #dbe6ef;
        }

        .stApp {
            font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
            color: var(--fg-body);
            background:
                radial-gradient(1200px 500px at -20% -10%, #dff3ff 0%, transparent 55%),
                radial-gradient(1000px 500px at 120% -20%, #e5f4ee 0%, transparent 50%),
                #f4f7fb;
        }

        h1, h2, h3, h4 {
            font-family: "Space Grotesk", "IBM Plex Sans", sans-serif !important;
            color: var(--fg-title);
            letter-spacing: -0.015em;
        }

        /* Keep contrast for content text without overriding interactive widgets. */
        .stApp [data-testid="stMarkdownContainer"],
        .stApp [data-testid="stMarkdownContainer"] p,
        .stApp [data-testid="stMarkdownContainer"] li,
        .stApp [data-testid="stMarkdownContainer"] small {
            color: var(--fg-body);
        }

        .stApp [data-testid="stMarkdownContainer"] h1,
        .stApp [data-testid="stMarkdownContainer"] h2,
        .stApp [data-testid="stMarkdownContainer"] h3,
        .stApp [data-testid="stMarkdownContainer"] h4 {
            color: var(--fg-title);
        }

        /* Ensure good contrast on dark interactive controls. */
        .stApp button,
        .stApp [role="tab"],
        .stApp [data-baseweb="tag"] {
            color: inherit;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #ffffff 0%, #f5f9fc 100%);
            border-right: 1px solid var(--line);
        }

        [data-testid="stSidebar"] .stMarkdown h1,
        [data-testid="stSidebar"] .stMarkdown h2,
        [data-testid="stSidebar"] .stMarkdown h3 {
            color: #0d334a;
        }

        [data-testid="stMetric"] {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 14px;
            padding: 10px 12px;
        }

        .finreg-hero {
            background: linear-gradient(120deg, #0b3954 0%, #1f6f8b 52%, #4ca4c7 100%);
            border-radius: 18px;
            padding: 22px 24px;
            color: #f8fdff;
            margin: 4px 0 14px 0;
            box-shadow: 0 10px 30px rgba(11, 57, 84, 0.2);
        }

        .finreg-hero h1 {
            margin: 0 0 6px 0;
            color: #ffffff !important;
            font-size: 2rem;
        }

        .finreg-hero p {
            margin: 0;
            font-size: 1.02rem;
            opacity: 0.95;
        }

        .finreg-chiprow {
            margin-top: 12px;
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
        }

        .finreg-chip {
            font-size: 0.78rem;
            padding: 4px 10px;
            border-radius: 999px;
            border: 1px solid rgba(255, 255, 255, 0.4);
            background: rgba(255, 255, 255, 0.12);
        }

        .finreg-hero,
        .finreg-hero p,
        .finreg-hero span {
            color: #f8fdff !important;
        }

        .block-container {
            padding-top: 1.25rem;
            max-width: 1320px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


_inject_design_system()


def _read_json_file(path: str) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning("JSON konnte nicht gelesen werden (%s): %s", path, e)
        return None


def _load_report_payload() -> dict | None:
    reports = st.session_state.reports
    if not reports:
        return None
    json_path = reports.get("json")
    if not json_path or not Path(json_path).exists():
        return None
    return _read_json_file(json_path)


def _flatten_befunde(report_payload: dict | None) -> list[dict]:
    if not report_payload:
        return []
    rows = []
    for sektion in report_payload.get("sektionen", []):
        for befund in sektion.get("befunde", []):
            rows.append(
                {
                    "sektion_id": sektion.get("id", ""),
                    "sektion_titel": sektion.get("titel", ""),
                    **befund,
                }
            )
    return rows


def _load_run_stats(report_payload: dict | None) -> dict | None:
    if not report_payload:
        return None
    direct = report_payload.get("token_stats")
    if direct:
        return {
            "token_stats": direct,
            "stats_file": report_payload.get("stats_file"),
        }

    stats_file = report_payload.get("stats_file")
    if not stats_file:
        return None
    stats_path = Path(stats_file)
    if not stats_path.exists():
        return None
    return _read_json_file(str(stats_path))


def _current_run_key(report_payload: dict | None) -> str:
    if not report_payload:
        return "run-unbekannt"
    meta = report_payload.get("meta", {})
    ts = (
        meta.get("audit_trail", {}).get("timestamp")
        or meta.get("pruefungsdatum")
        or "run-unbekannt"
    )
    return str(ts)


def _review_action_key(run_key: str, befund_id: str) -> str:
    return f"{run_key}:{befund_id}"


def _summarize_actions(run_key: str) -> dict:
    decisions = {"approved": 0, "rejected": 0, "reprompt": 0}
    for key, val in st.session_state.review_actions.items():
        if not key.startswith(f"{run_key}:"):
            continue
        decision = val.get("decision")
        if decision in decisions:
            decisions[decision] += 1
    return decisions


def _to_number(value):
    return value if isinstance(value, (int, float)) else 0


def _module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def _agent_delta_rows(
    current_token_stats: dict, previous_token_stats: dict
) -> list[dict]:
    curr_agents = current_token_stats.get("nach_agent", {}) or {}
    prev_agents = previous_token_stats.get("nach_agent", {}) or {}
    agent_names = sorted(set(curr_agents.keys()) | set(prev_agents.keys()))
    rows = []
    for name in agent_names:
        curr = curr_agents.get(name, {})
        prev = prev_agents.get(name, {})
        rows.append(
            {
                "agent": name,
                "curr_total": _to_number(curr.get("total")),
                "prev_total": _to_number(prev.get("total")),
                "delta_total": _to_number(curr.get("total"))
                - _to_number(prev.get("total")),
                "curr_input": _to_number(curr.get("input")),
                "curr_output": _to_number(curr.get("output")),
            }
        )
    return rows


def _build_befund_index(report_payload: dict) -> dict:
    return build_befund_index(report_payload, logger=logger)


def _build_drift_rows(index_a: dict, index_b: dict) -> list[dict]:
    return build_drift_rows(index_a, index_b, logger=logger)


def _build_evidence_graph_dot(befund: dict) -> str:
    """Build a compact Graphviz graph: Prüffeld -> Claims -> Sources."""
    befund_id = str(befund.get("id") or befund.get("prueffeld_id") or "BEFUND")
    frage = str(befund.get("frage", ""))[:60]
    label_befund = f"{befund_id}\\n{frage}".replace('"', "'")
    lines = [
        "digraph EvidenceGraph {",
        'rankdir="LR";',
        'graph [fontname="Arial"];',
        'node [shape=box, style="rounded,filled", fontname="Arial", fontsize=10];',
        'edge [fontname="Arial", fontsize=9];',
        f'"B0" [label="{label_befund}", fillcolor="#dbeafe"];',
    ]

    claims = befund.get("claim_list") or []
    if claims:
        for idx, claim in enumerate(claims, start=1):
            cid = str(claim.get("claim_id", f"C{idx}"))
            ctext = str(claim.get("text", ""))[:90].replace('"', "'")
            status = str(claim.get("status", "unverified"))
            lines.append(
                f'"CL{idx}" [label="{cid}\\n{status}\\n{ctext}", fillcolor="#fef3c7"];'
            )
            lines.append(f'"B0" -> "CL{idx}";')
            provenance = claim.get("provenance") or []
            if provenance:
                for pidx, prov in enumerate(provenance, start=1):
                    sid = str(prov.get("source", "unbekannt")).replace('"', "'")
                    pid = f"S{idx}_{pidx}"
                    lines.append(
                        f'"{pid}" [label="{sid}", shape=ellipse, fillcolor="#dcfce7"];'
                    )
                    lines.append(f'"CL{idx}" -> "{pid}";')
            else:
                sources = befund.get("quellen") or []
                for sidx, src in enumerate(sources, start=1):
                    sid = str(src).replace('"', "'")
                    pid = f"S{idx}_{sidx}"
                    lines.append(
                        f'"{pid}" [label="{sid}", shape=ellipse, fillcolor="#dcfce7"];'
                    )
                    lines.append(f'"CL{idx}" -> "{pid}";')
    else:
        for sidx, src in enumerate(befund.get("quellen") or [], start=1):
            sid = str(src).replace('"', "'")
            pid = f"S0_{sidx}"
            lines.append(
                f'"{pid}" [label="{sid}", shape=ellipse, fillcolor="#dcfce7"];'
            )
            lines.append(f'"B0" -> "{pid}";')

    lines.append("}")
    return "\n".join(lines)


def _find_source_path(source_name: str) -> str | None:
    if not source_name:
        return None
    input_dir = st.session_state.get("report_input_dir") or ""
    if not input_dir or not Path(input_dir).exists():
        return None
    base = Path(input_dir)
    max_depth = 5
    max_files = 3000
    scanned = 0
    for file in base.rglob("*"):
        if scanned >= max_files:
            logger.warning("Source-Scan abgebrochen nach %d Dateien", max_files)
            break
        if len(file.relative_to(base).parts) > max_depth:
            continue
        scanned += 1
        if file.is_file() and file.name == source_name:
            return str(file)
    return None


def _render_pdf_preview(path: str):
    pdf_bytes = Path(path).read_bytes()
    st.download_button(
        "📥 PDF öffnen / herunterladen",
        data=pdf_bytes,
        file_name=Path(path).name,
        mime="application/pdf",
    )
    st.caption(
        "Hinweis: Inline-PDF ist browserabhängig blockiert; Download/Öffnen ist stabil."
    )


def _extract_timeline(logs: list[str]) -> list[dict]:
    events = []
    for line in logs:
        msg = line.strip()
        icon = "ℹ️"
        if "Schritt 1/4" in msg:
            icon = "📂"
        elif "Schritt 2/4" in msg:
            icon = "🔍"
        elif "Schritt 3/4" in msg:
            icon = "📋"
        elif "Schritt 4/4" in msg:
            icon = "📝"
        elif "REVIEW" in msg:
            icon = "🔎"
        elif "Skeptiker" in msg:
            icon = "⚔️"
        elif "abgeschlossen" in msg:
            icon = "✅"
        events.append({"icon": icon, "message": msg})
    return events[-40:]


def _safe_run_key(run_key: str) -> str:
    safe = run_key.replace(":", "_").replace("/", "_").replace("\\", "_")
    return "".join(ch for ch in safe if ch.isalnum() or ch in ("_", "-", "."))


def _review_decisions_path(run_key: str) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR / f"review_decisions_{_safe_run_key(run_key)}.json"


def _collect_review_actions_for_run(run_key: str) -> list[dict]:
    return [
        {"befund_id": k[len(run_key) + 1 :], **v}
        for k, v in st.session_state.review_actions.items()
        if k.startswith(f"{run_key}:")
    ]


def _persist_review_actions_for_run(run_key: str):
    payload = {
        "run_key": run_key,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "decisions": _collect_review_actions_for_run(run_key),
    }
    _review_decisions_path(run_key).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _load_review_actions_for_run(run_key: str):
    if run_key in st.session_state.loaded_review_runs:
        return
    path = _review_decisions_path(run_key)
    if not path.exists():
        st.session_state.loaded_review_runs.add(run_key)
        return
    payload = _read_json_file(str(path)) or {}
    imported = 0
    for row in payload.get("decisions", []):
        befund_id = row.get("befund_id")
        if not befund_id:
            continue
        action_key = _review_action_key(run_key, befund_id)
        st.session_state.review_actions[action_key] = {
            "decision": row.get("decision", "approved"),
            "timestamp": row.get(
                "timestamp", datetime.now().isoformat(timespec="seconds")
            ),
            **({"note": row.get("note")} if row.get("note") else {}),
        }
        imported += 1
    st.session_state.loaded_review_runs.add(run_key)
    if imported:
        st.toast(f"{imported} Review-Entscheidungen aus Datei geladen.")


def _append_run_history(report_paths: dict) -> bool:
    json_path = report_paths.get("json")
    if not json_path or not Path(json_path).exists():
        return False
    payload = _read_json_file(json_path)
    if not payload:
        return False
    run_key = _current_run_key(payload)
    token_stats = (_load_run_stats(payload) or {}).get("token_stats", {})
    entry = {
        "run_key": run_key,
        "timestamp": run_key,
        "institution": (payload.get("meta") or {}).get("institution", ""),
        "regulatorik": (payload.get("meta") or {})
        .get("audit_trail", {})
        .get("regulatorik", ""),
        "token_stats": token_stats,
        "befund_index": _build_befund_index(payload),
    }
    existing = {
        e.get("run_key"): idx for idx, e in enumerate(st.session_state.run_history)
    }
    if run_key in existing:
        st.session_state.run_history[existing[run_key]] = entry
    else:
        st.session_state.run_history.append(entry)
    return True


def _restore_reports():
    """Einmal pro Arbeitsbereich die Historie und den jüngsten Bericht laden."""
    if st.session_state.get("history_loaded") == OUTPUT_DIR:
        return
    st.session_state.history_loaded = OUTPUT_DIR
    st.session_state.run_history = []
    st.session_state.reports = None
    st.session_state.report_input_dir = ""
    for path in sorted(
        OUTPUT_DIR.glob("*_pruefbericht_*.json"),
        key=lambda p: p.name.split("_pruefbericht_")[-1],
    ):
        paths = {
            key: str(file)
            for key, suffix in (
                ("json", ".json"),
                ("markdown", ".md"),
                ("html", ".html"),
            )
            if (file := path.with_suffix(suffix)).is_file() and not file.is_symlink()
        }
        if _append_run_history(paths):
            st.session_state.reports = paths
    if len(st.session_state.run_history) > 1:
        st.session_state.previous_run_stats = {
            "token_stats": st.session_state.run_history[-2]["token_stats"]
        }


# --- UI Sidebar ---
with st.sidebar:
    st.title("🏦 FinRegAgents v2.4")
    st.markdown("KI-Agenten für regulatorische Prüfungen")

    st.header("Konfiguration")
    data_class = st.selectbox(
        "Datenklasse", ["confidential", "customer", "internal", "public", "catalog"]
    )
    local_only = decide_route(data_class, risk_class="mittel").requires_local
    providers = ["ollama"] if local_only else list_providers()
    provider = st.selectbox(
        "LLM-Provider",
        providers,
        index=providers.index("ollama"),
        format_func=str.upper,
    )
    if local_only:
        st.caption("Lokale Verarbeitung mit Ollama und FastEmbed.")
    else:
        st.warning(
            "Nur freigegebene öffentliche Inhalte verwenden. Externe Anbieter sind auswählbar."
        )

    provider_key_env = {
        "anthropic": "ANTHROPIC_API_KEY",
        "openai": "OPENAI_API_KEY",
        "gemini": "GOOGLE_API_KEY",
        "mistral": "MISTRAL_API_KEY",
        "cohere": "COHERE_API_KEY",
        "grok": "XAI_API_KEY",
        "ollama": None,
    }
    required_key_env = provider_key_env.get(provider)
    provider_key = ""
    ollama_host = ""
    if required_key_env:
        provider_key = st.text_input(
            f"{provider.upper()} API Key",
            type="password",
            help="Nur für diese Sitzung. Leer lassen, um die Serverkonfiguration zu verwenden.",
        )
    else:
        try:
            ollama_host = validate_local_endpoint() if local_only else ollama_endpoint()
            st.caption("Der Betreiber legt den Ollama-Server fest.")
        except ValueError as exc:
            st.error(str(exc))

    st.divider()

    institution = st.text_input("Institution", "Musterbank AG")
    regulatorik = st.selectbox(
        "Regulatorik",
        options=list(KATALOG_REGISTRY.keys()),
        format_func=lambda x: KATALOG_LABELS.get(x, x.upper()),
    )

    with st.expander("Erweiterte Einstellungen"):
        if provider == "ollama":
            installed = list_ollama_models(ollama_host) if ollama_host else []
            if installed:
                default_ollama = default_model("ollama")
                # vorausgewählt: konfiguriertes Default, sonst erstes installiertes Modell
                default_idx = (
                    installed.index(default_ollama)
                    if default_ollama in installed
                    else 0
                )
                model = st.selectbox(
                    "Modell (lokal installiert)",
                    options=installed,
                    index=default_idx,
                    help="Aus dem Ollama-Host geladen. Weitere via `ollama pull <name>`.",
                )
            else:
                model = st.text_input(
                    "Modell",
                    value=default_model(provider),
                    help=f"Keine Modelle unter {ollama_host} gefunden – Name manuell eingeben "
                    "oder Ollama starten / `ollama pull <name>`.",
                )
        else:
            model = st.text_input("Modell", value=default_model(provider))
        top_k = st.slider("RAG Chunks (Top-K)", min_value=3, max_value=20, value=8)
        use_local_embeddings = provider not in {"openai", "gemini"} or st.checkbox(
            "Lokale Embeddings nutzen (FastEmbed)",
            value=True,
            help="Beim Deaktivieren erhält der gewählte Anbieter auch die Texte zur Vektorisierung.",
        )
        skeptiker = st.checkbox(
            "Skeptiker-Agent aktivieren ⚔️",
            value=False,
            help="Adversariales Review der Ergebnisse",
        )
        skeptiker_only_konform = (
            st.checkbox("Skeptiker nur für 'konform'", value=False)
            if skeptiker
            else False
        )

# --- UI Main Area ---
st.markdown(
    """
    <section class="finreg-hero">
      <h1>FinRegAgents v2.4</h1>
      <p>Regulatorische Prüfungen mit klarer Evidenz, Guardrails und nachvollziehbaren Entscheidungen.</p>
      <div class="finreg-chiprow">
        <span class="finreg-chip">Streamlit Control Center</span>
        <span class="finreg-chip">Skeptiker & Adversarial Ready</span>
        <span class="finreg-chip">Audit-Trail inklusive</span>
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)
st.title("Prüfungszentrale")

setup_tab, result_tab = st.tabs(["📄 Dokumente & Start", "📊 Ergebnisse"])

with setup_tab:
    st.subheader("Dokumenten-Input")
    input_mode = st.radio("Input-Methode", ["Lokales Verzeichnis", "Upload (temporär)"])

    input_dir = ""
    if input_mode == "Lokales Verzeichnis":
        # Nur vom Betreiber bereitgestellte Eingaben anbieten, keine fremden Sitzungen.
        roots = [os.environ.get("FINREG_INPUT_DIR", "./docs"), "./demo"]
        selected = st.selectbox("Dokumentenverzeichnis", list(dict.fromkeys(roots)))
        if Path(selected).is_dir():
            input_dir = selected
        else:
            st.warning("Das bereitgestellte Verzeichnis fehlt.")
    else:
        # File uploader logic
        uploaded_files = st.file_uploader(
            "Dokumente hochladen (PDF, Excel, JSON/YAML, Bilder)",
            type=sorted(UPLOAD_EXTENSIONS),
            accept_multiple_files=True,
        )
        if uploaded_files:
            upload_error = validate_uploads(uploaded_files)
            if upload_error:
                st.error(upload_error)
            upload_ids = [f.file_id for f in uploaded_files]
            folder = st.session_state.get("upload_folder")
            if (
                not upload_error
                and st.session_state.get("prepared_uploads") == upload_ids
                and folder
                and Path(folder.name).is_dir()
            ):
                input_dir = folder.name
            if st.button(
                "Dateien für Prüfung vorbereiten", disabled=bool(upload_error)
            ):
                input_dir = str(prepare_uploads(uploaded_files))
                st.success(
                    f"{len(uploaded_files)} Dateien für die Prüfung vorbereitet."
                )
                st.session_state.prepared_uploads = upload_ids
                st.session_state.reports = None
    if input_dir != st.session_state.input_dir:
        st.session_state.reports = None
    st.session_state.input_dir = input_dir
    _restore_reports()
    st.divider()

    embedding_provider = "fastembed" if use_local_embeddings else provider
    if not _module_available(f"llama_index.embeddings.{embedding_provider}"):
        st.error(
            f"Embedding-Modul für {embedding_provider} fehlt. Bitte die Abhängigkeiten installieren."
        )
        embedding_provider = None
    provider_key_ok = (
        bool(
            provider_key
            or os.environ.get(required_key_env)
            or (provider == "gemini" and os.getenv("GEMINI_API_KEY"))
        )
        if required_key_env
        else bool(ollama_host)
    )
    embedding_ok = embedding_provider is not None
    can_run = bool(input_dir) and provider_key_ok and embedding_ok
    if not input_dir:
        st.info(
            "Wähle ein Dokumentenverzeichnis oder bereite die hochgeladenen Dateien vor."
        )
    if not provider_key_ok:
        st.info("Bitte die Zugangsdaten des gewählten Anbieters prüfen.")

    if st.button(
        "🚀 Prüfung starten",
        disabled=not can_run,
        type="primary",
    ):
        st.session_state.logs = []
        st.session_state.reports = None
        st.session_state.review_actions = {}
        st.session_state.loaded_review_runs.clear()
        st.session_state.reprompt_notes = {}
        existing_stats = OUTPUT_DIR / "run_stats.json"
        st.session_state.previous_run_stats = (
            _read_json_file(str(existing_stats)) if existing_stats.exists() else None
        )

        log_placeholder = st.empty()

        with st.spinner(f"Führe {KATALOG_LABELS.get(regulatorik, regulatorik)} aus..."):
            pipeline = AuditPipeline(
                input_dir=input_dir,
                institution=institution,
                regulatorik=regulatorik,
                output_dir=str(OUTPUT_DIR),
                provider=provider,
                data_class=data_class,
                enforce_routing=True,
                api_key=provider_key or None,
                model=model,
                embedding_provider=embedding_provider,
                top_k=top_k,
                skeptiker=skeptiker,
                skeptiker_only_konform=skeptiker_only_konform,
                verbose=True,
            )

            original_log = pipeline._log

            def st_log(msg):
                original_log(msg)
                if msg.strip():
                    st.session_state.logs.append(msg.strip())
                    formatted_logs = "\n".join(st.session_state.logs[-30:])
                    log_placeholder.code(formatted_logs, language="text")

            pipeline._log = st_log

            try:
                report_paths = pipeline.run()
                st.session_state.reports = report_paths
                st.session_state.report_input_dir = input_dir
                _append_run_history(report_paths)
                st.info(
                    "Prüflauf beendet. Den Freigabestatus findest du unter Ergebnisse."
                )
            except Exception as e:
                st.error(f"Fehler während der Prüfung: {str(e)}")
                msg = str(e).lower()
                if "insufficient_quota" in msg or "exceeded your current quota" in msg:
                    st.info(
                        "OpenAI-Quota erreicht. Empfehlung: "
                        "In 'Erweiterte Einstellungen' lokale Embeddings aktivieren "
                        "oder OpenAI-Billing/Quota erhöhen."
                    )

with result_tab:
    st.subheader("Ergebnisse & Review")
    reports = st.session_state.reports
    report_payload = _load_report_payload()
    flat_befunde = _flatten_befunde(report_payload)

    if not reports:
        st.info("Noch keine Ergebnisse vorhanden. Starte eine Prüfung im ersten Tab.")
    else:
        gate = (report_payload or {}).get("zusammenfassung", {}).get("gate", {})
        (st.success if gate.get("passed") else st.warning)(
            gate.get("note", "Keine Freigabe ermittelt.")
        )
        run_key = _current_run_key(report_payload)
        _load_review_actions_for_run(run_key)
        (
            overview_subtab,
            queue_subtab,
            explain_subtab,
            run_subtab,
            report_subtab,
        ) = st.tabs(
            [
                "🧭 Übersicht",
                "🧑‍⚖️ Review-Queue",
                "🔎 Explainability",
                "📈 Run-Transparenz",
                "📄 Reports",
            ]
        )

        with overview_subtab:
            summary = (report_payload or {}).get("zusammenfassung", {})
            total = summary.get("total_prueffelder", 0)
            review_required = summary.get("review_erforderlich", 0)
            avg_conf = summary.get("avg_confidence", 0.0)
            disputed = summary.get("disputed", 0)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Prüffelder", total)
            c2.metric("Review erforderlich", review_required)
            c3.metric("Ø Confidence", f"{avg_conf:.0%}" if avg_conf else "0%")
            c4.metric("Strittig", disputed)

            if report_payload:
                st.markdown("### Laufzusammenfassung")
                st.json(summary)
            else:
                st.warning("JSON-Report konnte nicht geladen werden.")
            st.caption(f"Run-ID: {run_key}")

        with queue_subtab:
            queue_items = [
                b for b in flat_befunde if b.get("review_erforderlich", False) is True
            ]
            queue_items.sort(
                key=lambda x: (
                    x.get("confidence", 0.0),
                    x.get("sektion_id", ""),
                    x.get("id", ""),
                )
            )
            st.caption(
                f"{len(queue_items)} Befunde in der Review-Queue (confidence-basiert sortiert)."
            )
            action_stats = _summarize_actions(run_key)
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Queue gesamt", len(queue_items))
            q2.metric("Approved", action_stats["approved"])
            q3.metric("Rejected", action_stats["rejected"])
            q4.metric("Re-Prompt", action_stats["reprompt"])

            filter_col1, filter_col2, filter_col3 = st.columns([2, 2, 2])
            levels = sorted(
                {str(i.get("confidence_level", "low")) for i in queue_items}
            ) or ["low", "medium", "high"]
            selected_levels = filter_col1.multiselect(
                "Confidence-Level",
                options=levels,
                default=levels,
            )
            sektionen = sorted({str(i.get("sektion_id", "")) for i in queue_items})
            selected_sektion = filter_col2.selectbox(
                "Sektion",
                options=["Alle"] + sektionen,
                index=0,
            )
            decision_filter = filter_col3.selectbox(
                "Review-Status",
                options=["Alle", "Offen", "Approved", "Rejected", "Re-Prompt"],
                index=0,
            )

            filtered_queue = []
            for item in queue_items:
                if item.get("confidence_level", "low") not in selected_levels:
                    continue
                if (
                    selected_sektion != "Alle"
                    and item.get("sektion_id") != selected_sektion
                ):
                    continue
                befund_id = item.get("id", "unbekannt")
                action_key = _review_action_key(run_key, befund_id)
                decision = (
                    st.session_state.review_actions.get(action_key, {}).get("decision")
                    or "offen"
                )
                if decision_filter == "Offen" and decision != "offen":
                    continue
                if decision_filter == "Approved" and decision != "approved":
                    continue
                if decision_filter == "Rejected" and decision != "rejected":
                    continue
                if decision_filter == "Re-Prompt" and decision != "reprompt":
                    continue
                filtered_queue.append(item)

            st.caption(f"Gefilterte Befunde: {len(filtered_queue)}")
            if st.button("Review-Entscheidungen zurücksetzen"):
                st.session_state.review_actions = {
                    k: v
                    for k, v in st.session_state.review_actions.items()
                    if not k.startswith(f"{run_key}:")
                }
                st.session_state.reprompt_notes = {}
                for k in list(st.session_state.keys()):
                    if k.startswith("reprompt_"):
                        del st.session_state[k]
                path = _review_decisions_path(run_key)
                if path.exists():
                    path.unlink()
                st.rerun()

            import_file = st.file_uploader(
                "Review-Entscheidungen importieren (JSON)",
                type=["json"],
                key=f"import_review_{run_key}",
            )
            if import_file and st.button(
                "Import anwenden", key=f"apply_import_{run_key}"
            ):
                try:
                    payload = json.loads(import_file.getvalue().decode("utf-8"))
                    imported = 0
                    for row in payload.get("decisions", []):
                        befund_id = row.get("befund_id")
                        if not befund_id:
                            continue
                        action_key = _review_action_key(run_key, befund_id)
                        st.session_state.review_actions[action_key] = {
                            "decision": row.get("decision", "approved"),
                            "timestamp": row.get(
                                "timestamp",
                                datetime.now().isoformat(timespec="seconds"),
                            ),
                            **({"note": row.get("note")} if row.get("note") else {}),
                        }
                        imported += 1
                    st.success(f"{imported} Entscheidungen importiert.")
                    _persist_review_actions_for_run(run_key)
                    st.rerun()
                except Exception as e:
                    st.error(f"Import fehlgeschlagen: {e}")

            export_payload = {
                "run_key": run_key,
                "decisions": _collect_review_actions_for_run(run_key),
            }
            st.download_button(
                "Review-Entscheidungen exportieren (JSON)",
                data=json.dumps(export_payload, ensure_ascii=False, indent=2),
                file_name=f"review_queue_{run_key.replace(':', '_')}.json",
                mime="application/json",
            )
            csv_rows = []
            for item in filtered_queue:
                befund_id = item.get("id", "")
                action_key = _review_action_key(run_key, befund_id)
                action = st.session_state.review_actions.get(action_key, {})
                csv_rows.append(
                    {
                        "run_key": run_key,
                        "sektion": item.get("sektion_id", ""),
                        "befund_id": befund_id,
                        "frage": item.get("frage", ""),
                        "bewertung": item.get("bewertung", ""),
                        "confidence_level": item.get("confidence_level", ""),
                        "confidence": item.get("confidence", 0.0),
                        "review_decision": action.get("decision", "offen"),
                        "review_timestamp": action.get("timestamp", ""),
                        "reprompt_note": action.get("note", ""),
                    }
                )
            csv_buffer = io.StringIO()
            if csv_rows:
                writer = csv.DictWriter(csv_buffer, fieldnames=list(csv_rows[0].keys()))
                writer.writeheader()
                writer.writerows(
                    {key: safe_csv_cell(value) for key, value in row.items()}
                    for row in csv_rows
                )
            st.download_button(
                "Queue-Übersicht exportieren (CSV)",
                data=csv_buffer.getvalue(),
                file_name=f"review_queue_{run_key.replace(':', '_')}.csv",
                mime="text/csv",
            )

            if not queue_items:
                st.success("Keine offenen Review-Befunde im aktuellen Run.")
            for item in filtered_queue:
                befund_id = item.get("id", "unbekannt")
                action_key = _review_action_key(run_key, befund_id)
                action = st.session_state.review_actions.get(action_key)
                with st.expander(
                    f"{befund_id} · {item.get('frage', '')[:90]}",
                    expanded=False,
                ):
                    st.markdown(
                        f"**Sektion:** `{item.get('sektion_id', '')}`  \n"
                        f"**Bewertung:** `{item.get('bewertung', '')}`  \n"
                        f"**Confidence:** `{item.get('confidence_level', 'low')}` ({item.get('confidence', 0.0):.0%})"
                    )
                    reasons = item.get("low_confidence_reasons", [])
                    if reasons:
                        st.markdown(
                            f"**Low-Confidence-Reasons:** `{', '.join(reasons)}`"
                        )
                    if action:
                        st.info(
                            f"Aktueller Review-Status: {action['decision']} ({action['timestamp']})"
                        )

                    c1, c2, c3 = st.columns(3)
                    if c1.button("Approve", key=f"approve_{befund_id}"):
                        st.session_state.review_actions[action_key] = {
                            "decision": "approved",
                            "timestamp": datetime.now().isoformat(timespec="seconds"),
                        }
                        _persist_review_actions_for_run(run_key)
                        st.rerun()
                    if c2.button("Reject", key=f"reject_{befund_id}"):
                        st.session_state.review_actions[action_key] = {
                            "decision": "rejected",
                            "timestamp": datetime.now().isoformat(timespec="seconds"),
                        }
                        _persist_review_actions_for_run(run_key)
                        st.rerun()
                    reprompt_key = f"reprompt_{befund_id}"
                    if reprompt_key not in st.session_state:
                        st.session_state[reprompt_key] = (
                            "Bitte prüfe den Befund erneut mit Fokus auf ..."
                        )
                    note = st.text_area(
                        "Re-Prompt-Anweisung",
                        key=reprompt_key,
                        height=90,
                    )
                    if c3.button(
                        "Re-Prompt markieren", key=f"reprompt_btn_{befund_id}"
                    ):
                        st.session_state.review_actions[action_key] = {
                            "decision": "reprompt",
                            "timestamp": datetime.now().isoformat(timespec="seconds"),
                            "note": note,
                        }
                        _persist_review_actions_for_run(run_key)
                        st.rerun()

            by_section = {}
            for item in queue_items:
                section = item.get("sektion_id", "UNBEKANNT")
                by_section.setdefault(
                    section,
                    {
                        "sektion": section,
                        "queue_total": 0,
                        "approved": 0,
                        "rejected": 0,
                        "reprompt": 0,
                    },
                )
                by_section[section]["queue_total"] += 1
                action_key = _review_action_key(run_key, item.get("id", ""))
                decision = st.session_state.review_actions.get(action_key, {}).get(
                    "decision"
                )
                if decision in ("approved", "rejected", "reprompt"):
                    by_section[section][decision] += 1
            if by_section:
                st.markdown("### Fortschritt pro Sektion")
                st.dataframe(list(by_section.values()))

        with explain_subtab:
            if not flat_befunde:
                st.info("Noch keine Befunddaten verfügbar.")
            else:
                preview_rows = [
                    {
                        "id": b.get("id"),
                        "sektion": b.get("sektion_id"),
                        "bewertung": b.get("bewertung"),
                        "confidence": round(float(b.get("confidence", 0.0)), 3),
                        "review": b.get("review_erforderlich"),
                    }
                    for b in flat_befunde
                ]
                st.dataframe(preview_rows, height=220)
                labels = [
                    f"{b.get('id', '?')} · {b.get('sektion_id', '')} · {b.get('frage', '')[:70]}"
                    for b in flat_befunde
                ]
                selected_label = st.selectbox("Befund auswählen", labels)
                selected_idx = labels.index(selected_label)
                b = flat_befunde[selected_idx]

                left, right = st.columns([2, 3])
                with left:
                    st.markdown("### Bewertung & Guardrails")
                    st.markdown(
                        f"**Bewertung:** `{b.get('bewertung', '')}`  \n"
                        f"**Confidence:** `{b.get('confidence_level', 'low')}` ({b.get('confidence', 0.0):.0%})  \n"
                        f"**Review erforderlich:** `{b.get('review_erforderlich', False)}`"
                    )
                    st.markdown("### Confidence-Guards")
                    st.json(b.get("confidence_guards", {}))
                    st.markdown("### Validierungshinweise")
                    hints = b.get("validierungshinweise", [])
                    if hints:
                        for hint in hints:
                            st.markdown(f"- {hint}")
                    else:
                        st.caption("Keine Validierungshinweise.")

                with right:
                    st.markdown("### Quellen & Evidenz")
                    sources = b.get("quellen", [])
                    if sources:
                        st.markdown("**Quellen:**")
                        for src in sources:
                            st.markdown(f"- `{src}`")
                        selected_source = st.selectbox(
                            "Quelle für Detailansicht",
                            options=sources,
                            key=f"source_select_{b.get('id', 'x')}",
                        )
                        source_path = _find_source_path(selected_source)
                        if source_path:
                            st.caption(f"Datei gefunden: {source_path}")
                            p = Path(source_path)
                            if p.suffix.lower() == ".pdf":
                                with st.expander("PDF-Vorschau öffnen", expanded=False):
                                    _render_pdf_preview(source_path)
                            else:
                                with st.expander(
                                    "Datei-Inhalt (Textvorschau)", expanded=False
                                ):
                                    if p.suffix.lower() in {
                                        ".txt",
                                        ".log",
                                        ".json",
                                        ".yaml",
                                        ".yml",
                                        ".md",
                                        ".csv",
                                    }:
                                        content = p.read_text(
                                            encoding="utf-8", errors="ignore"
                                        )
                                        st.code(content[:6000], language="text")
                                    else:
                                        st.info(
                                            "Kein Inline-Preview für diesen Dateityp verfügbar."
                                        )
                        else:
                            st.caption(
                                "Quelle aktuell nicht im aktiven Input-Verzeichnis gefunden."
                            )
                    textstellen = b.get("belegte_textstellen", [])
                    if textstellen:
                        st.markdown("**Belegte Textstellen:**")
                        for t in textstellen:
                            st.markdown(f"> {t}")
                    st.markdown("### Claim-Provenance")
                    claims = b.get("claim_list", [])
                    if claims:
                        st.json(claims)
                        st.markdown("### Visual Evidence Graph")
                        st.graphviz_chart(_build_evidence_graph_dot(b))
                    else:
                        st.caption("Keine Claim-Liste vorhanden.")
                        if b.get("quellen"):
                            st.markdown("### Visual Evidence Graph")
                            st.graphviz_chart(_build_evidence_graph_dot(b))

        with run_subtab:
            stats_payload = _load_run_stats(report_payload)
            st.markdown("### Token & Kosten")
            if not stats_payload:
                st.info("Keine run_stats/token_stats verfügbar.")
            else:
                token_stats = stats_payload.get("token_stats", {})
                costs = token_stats.get("kosten_schaetzung", {})
                gesamt = token_stats.get("gesamt", {})
                r1, r2, r3, r4 = st.columns(4)
                r1.metric("Total Tokens", gesamt.get("total", 0))
                r2.metric("Input Tokens", gesamt.get("input", 0))
                r3.metric("Output Tokens", gesamt.get("output", 0))
                r4.metric(
                    "Kosten (USD)",
                    f"{costs.get('total_cost', 0):.4f}"
                    if isinstance(costs.get("total_cost"), (int, float))
                    else costs.get("total_cost", "n/a"),
                )
                st.markdown("#### Tokens nach Agent")
                st.json(token_stats.get("nach_agent", {}))
                stats_file = stats_payload.get("stats_file")
                if stats_file:
                    st.caption(f"Stats-Datei: {stats_file}")

                previous = st.session_state.previous_run_stats or {}
                prev_token_stats = previous.get("token_stats", {})
                if prev_token_stats:
                    prev_total = _to_number(
                        prev_token_stats.get("gesamt", {}).get("total")
                    )
                    curr_total = _to_number(gesamt.get("total"))
                    prev_cost = _to_number(
                        prev_token_stats.get("kosten_schaetzung", {}).get("total_cost")
                    )
                    curr_cost = _to_number(costs.get("total_cost"))
                    st.markdown("#### Delta zum vorherigen Run")
                    d1, d2 = st.columns(2)
                    d1.metric("Δ Total Tokens", curr_total - prev_total)
                    d2.metric("Δ Kosten (USD)", f"{curr_cost - prev_cost:.4f}")
                    delta_rows = _agent_delta_rows(token_stats, prev_token_stats)
                    if delta_rows:
                        st.markdown("#### Delta pro Agent")
                        st.dataframe(delta_rows)
                else:
                    st.caption("Kein vorheriger Run für Delta-Vergleich verfügbar.")

                history = st.session_state.run_history or []
                if history:
                    st.markdown("### Run-Historie Vergleich (A/B)")
                    options = []
                    for h in history:
                        ts = h.get("timestamp", "")
                        rk = h.get("run_key", "")
                        inst = h.get("institution", "")
                        options.append(f"{rk} | {inst} | {ts}")
                    if options:
                        if len(options) < 2:
                            st.info(
                                "Mindestens 2 Runs für Drift-Vergleich erforderlich."
                            )
                            history_rows = [
                                {
                                    "run_key": h.get("run_key"),
                                    "timestamp": h.get("timestamp"),
                                    "institution": h.get("institution"),
                                    "total_tokens": _to_number(
                                        h.get("token_stats", {})
                                        .get("gesamt", {})
                                        .get("total")
                                    ),
                                }
                                for h in history
                            ]
                            st.markdown("#### Historie")
                            st.dataframe(history_rows)
                        else:
                            col_a, col_b = st.columns(2)
                            idx_b = len(options) - 1
                            idx_a = max(0, idx_b - 1)
                            run_a_label = col_a.selectbox(
                                "Run A",
                                options=options,
                                index=idx_a,
                                key="run_compare_a",
                            )
                            run_b_label = col_b.selectbox(
                                "Run B",
                                options=options,
                                index=idx_b,
                                key="run_compare_b",
                            )
                            run_a = history[options.index(run_a_label)]
                            run_b = history[options.index(run_b_label)]
                            a_stats = run_a.get("token_stats", {})
                            b_stats = run_b.get("token_stats", {})
                            a_total = _to_number(a_stats.get("gesamt", {}).get("total"))
                            b_total = _to_number(b_stats.get("gesamt", {}).get("total"))
                            a_cost = _to_number(
                                a_stats.get("kosten_schaetzung", {}).get("total_cost")
                            )
                            b_cost = _to_number(
                                b_stats.get("kosten_schaetzung", {}).get("total_cost")
                            )
                            c_a, c_b = st.columns(2)
                            c_a.metric("Δ Tokens (B - A)", b_total - a_total)
                            c_b.metric("Δ Kosten (B - A)", f"{b_cost - a_cost:.4f}")
                            ab_delta = _agent_delta_rows(b_stats, a_stats)
                            if ab_delta:
                                st.markdown("#### Delta pro Agent (B vs A)")
                                st.dataframe(ab_delta)
                            drift_rows = _build_drift_rows(
                                run_a.get("befund_index", {}),
                                run_b.get("befund_index", {}),
                            )
                            if drift_rows:
                                changed = [
                                    r for r in drift_rows if r["status"] != "gleich"
                                ]
                                worsened = [
                                    r
                                    for r in drift_rows
                                    if r["status"] == "verschlechtert"
                                ]
                                improved = [
                                    r for r in drift_rows if r["status"] == "verbessert"
                                ]
                                st.markdown("#### Compliance-Drift (Bewertungs-Diff)")
                                d1, d2, d3 = st.columns(3)
                                d1.metric("Geänderte Prüffelder", len(changed))
                                d2.metric("Verschlechtert", len(worsened))
                                d3.metric("Verbessert", len(improved))
                                only_changes = st.checkbox(
                                    "Nur Änderungen anzeigen (A/B)",
                                    value=True,
                                    key="drift_only_changes",
                                )
                                table = changed if only_changes else drift_rows
                                st.dataframe(table, height=280)
                            else:
                                st.caption(
                                    "Drift-Daten für diesen Run-Vergleich nicht verfügbar."
                                )
                            history_rows = [
                                {
                                    "run_key": h.get("run_key"),
                                    "timestamp": h.get("timestamp"),
                                    "institution": h.get("institution"),
                                    "total_tokens": _to_number(
                                        h.get("token_stats", {})
                                        .get("gesamt", {})
                                        .get("total")
                                    ),
                                }
                                for h in history
                            ]
                            st.markdown("#### Historie")
                            st.dataframe(history_rows)

            st.markdown("### Live-Logs (letzte 30 Zeilen)")
            if st.session_state.logs:
                st.code("\n".join(st.session_state.logs[-30:]), language="text")
                st.markdown("### Ereignis-Timeline")
                for ev in _extract_timeline(st.session_state.logs):
                    st.markdown(f"- {ev['icon']} {ev['message']}")
            else:
                st.caption("Noch keine Logs verfügbar.")

        with report_subtab:
            col1, col2, col3 = st.columns(3)

            if "json" in reports and os.path.exists(reports["json"]):
                with open(reports["json"], "r", encoding="utf-8") as f:
                    col1.download_button(
                        "🔽 JSON herunterladen",
                        f.read(),
                        file_name=Path(reports["json"]).name,
                        mime="application/json",
                    )

            md_content = ""
            if "markdown" in reports and os.path.exists(reports["markdown"]):
                with open(reports["markdown"], "r", encoding="utf-8") as f:
                    md_content = f.read()
                    col2.download_button(
                        "🔽 Markdown herunterladen",
                        md_content,
                        file_name=Path(reports["markdown"]).name,
                        mime="text/markdown",
                    )

            if "html" in reports and os.path.exists(reports["html"]):
                with open(reports["html"], "r", encoding="utf-8") as f:
                    col3.download_button(
                        "🔽 HTML herunterladen",
                        f.read(),
                        file_name=Path(reports["html"]).name,
                        mime="text/html",
                    )

            st.divider()
            st.markdown("### Report Vorschau (Markdown)")
            if md_content:
                with st.container(height=600):
                    st.markdown(md_content)
            else:
                st.info("Kein Markdown-Report für Vorschau verfügbar.")

"""Berichte eines Browser-Tabs wiederherstellen, ohne Zugangsdaten in der URL."""

import hashlib
import re
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st


_tab = st.components.v2.component(
    "finreg_workspace",
    js="""
    export default function({data, setTriggerValue}) {
        const key = "finreg.workspace:" + location.pathname;
        let token = data;
        try {
            const saved = sessionStorage.getItem(key);
            if (saved && /^[a-f0-9]{64}$/.test(saved)) token = saved;
            else sessionStorage.setItem(key, token);
        } catch {
            // Bei gesperrtem Browserspeicher gilt der Schlüssel nur für diese Sitzung.
        }
        setTriggerValue("token", token);
    }
    """,
)


def workspace_id() -> str:
    """Nur den Hash des zufälligen Tab-Schlüssels als Verzeichnisnamen verwenden."""
    state = st.session_state
    if "workspace_id" not in state:
        state.tab_key = secrets.token_hex(32)
        state.workspace_id = hashlib.sha256(state.tab_key.encode()).hexdigest()
    if not state.get("workspace_bound"):
        result = _tab(
            data=state.tab_key, key="finreg_tab", on_token_change=lambda: None
        )
        token = result.token
        if isinstance(token, str) and re.fullmatch("[a-f0-9]{64}", token):
            state.workspace_bound = True
            # Nur vor der ersten Aktivität darf der Browser einen alten Tab fortsetzen.
            if not state.run_history and not state.get("prepared_uploads"):
                state.workspace_id = hashlib.sha256(token.encode()).hexdigest()
            del state.tab_key
    return state.workspace_id


def prepare_uploads(files) -> Path:
    """Temporäre Kopien nur für die Lebensdauer der Streamlit-Sitzung halten."""
    from ui_security import upload_path

    root = Path("streamlit_tmp_docs")
    root.mkdir(exist_ok=True)
    folder = TemporaryDirectory(dir=root)
    for file in files:
        path = Path(folder.name) / upload_path(file.name)
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(file.getbuffer())
    old = st.session_state.get("upload_folder")
    st.session_state.upload_folder = folder
    if old is not None:
        old.cleanup()
    return Path(folder.name)

"""
ETF Data Normalizer — Streamlit UI
==================================

Thin Streamlit front-end that delegates all parsing and normalisation logic
to ``etf_normalizer.py``. Run with:

    streamlit run app.py

Configure the Gemini API key via either:
- the ``GOOGLE_API_KEY`` environment variable, or
- ``.streamlit/secrets.toml`` with ``GOOGLE_API_KEY = "..."``.
"""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from etf_normalizer import configure_gemini, process_file


# --------------------------------------------------------------------------
# API key resolution (env first, Streamlit secrets second)
# --------------------------------------------------------------------------

def _resolve_api_key() -> str:
    """Resolve the Gemini API key from the environment or Streamlit secrets,
    raising RuntimeError if neither source provides a value."""
    key = os.environ.get("GOOGLE_API_KEY")
    if key:
        return key
    try:
        secret_key = st.secrets["GOOGLE_API_KEY"]  # type: ignore[index]
        if secret_key:
            return secret_key
    except Exception:
        pass
    raise RuntimeError(
        "GOOGLE_API_KEY is not configured. Set it as an environment variable "
        "or add it to .streamlit/secrets.toml before launching the app."
    )


configure_gemini(_resolve_api_key())


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------

st.set_page_config(page_title="ETF Data Normalizer", page_icon="📊", layout="wide")

st.title("📊 ETF Data Normalizer")
st.write(
    "Upload a holdings report from any ETF issuer and receive a clean, "
    "analysis-ready table with a single, consistent schema."
)

st.info(
    "**Supported formats:** PDF, CSV, Excel (.xlsx / .xls).  \n"
    "**Output schema:** `Ticker`, `Name`, `Weight` (decimal fraction in [0, 1]), `Sector`."
)

uploaded_file = st.file_uploader(
    "Upload an ETF holdings report",
    type=["pdf", "csv", "xlsx", "xls"],
    accept_multiple_files=False,
)

if uploaded_file is None:
    st.caption("Awaiting file upload…")
    st.stop()

with st.spinner(
    f"Processing `{uploaded_file.name}` — extracting and normalising holdings…"
):
    try:
        df = process_file(uploaded_file)
    except Exception as exc:
        print(f"[ui] Unhandled processing error: {exc}")
        st.error(
            "Sorry, the file could not be processed. "
            "Please verify the format and try again."
        )
        st.stop()

if df is None or df.empty:
    st.warning(
        "No holdings could be extracted from this file. The document may not "
        "contain a recognisable holdings table, or the report may be image-only. "
        "Try a different report or format."
    )
    st.stop()

st.success(f"Extracted **{len(df)}** holdings from `{uploaded_file.name}`.")

# Summary metrics
weight_numeric = pd.to_numeric(df["Weight"], errors="coerce")
total_weight = weight_numeric.sum()
sectors_clean = df["Sector"].dropna().astype(str).str.strip()
n_sectors = sectors_clean[sectors_clean != ""].nunique() if len(sectors_clean) else 0

col1, col2, col3 = st.columns(3)
col1.metric("Holdings", f"{len(df):,}")
col2.metric(
    "Aggregate weight",
    f"{total_weight:.2%}" if pd.notna(total_weight) else "—",
)
col3.metric("Sectors covered", f"{n_sectors}")

st.dataframe(df, use_container_width=True)

st.download_button(
    label="⬇️ Download normalised CSV",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="normalized_holdings.csv",
    mime="text/csv",
)

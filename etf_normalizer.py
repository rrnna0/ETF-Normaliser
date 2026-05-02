"""
ETF Data Normalizer — Core Module (standalone)
==============================================

Pure backend for normalising ETF holdings reports. Takes messy issuer reports
(PDF / CSV / Excel) and returns a clean DataFrame with exactly four columns:
``Ticker``, ``Name``, ``Weight``, ``Sector``.

This module has NO Streamlit dependency. It can be:

1. Imported as a Python module (e.g. from a notebook or another script):

        import os
        os.environ["GOOGLE_API_KEY"] = "your-key-here"

        from etf_normalizer import configure_gemini, process_file_path
        configure_gemini()
        df = process_file_path("vanguard_holdings.pdf")
        print(df.head())

2. Invoked from the command line:

        export GOOGLE_API_KEY="your-key-here"
        python etf_normalizer.py vanguard_holdings.pdf -o normalized.csv
        python etf_normalizer.py blackrock_holdings.csv          # prints to stdout
        python etf_normalizer.py betashares.xlsx --api-key ...   # explicit key

Requirements: ``pandas``, ``PyPDF2``, ``google-generativeai``, ``openpyxl``.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import PyPDF2
import google.generativeai as genai


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

GEMINI_MODEL = "gemini-2.0-flash"
CANONICAL_COLUMNS = ["Ticker", "Name", "Weight", "Sector"]
MAX_PDF_CHARS = 30_000
MAX_CSV_PREVIEW_ROWS = 50

_GEMINI_CONFIGURED = False


def configure_gemini(api_key: Optional[str] = None) -> None:
    """Configure the Gemini client. Provide ``api_key`` explicitly or rely on the
    ``GOOGLE_API_KEY`` environment variable. Raises ``RuntimeError`` if neither
    source provides a key. Safe to call repeatedly."""
    global _GEMINI_CONFIGURED
    key = api_key or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Pass --api-key on the CLI, set the "
            "GOOGLE_API_KEY environment variable, or call configure_gemini("
            "api_key=...) before invoking the parser."
        )
    genai.configure(api_key=key)
    _GEMINI_CONFIGURED = True


def _ensure_configured() -> None:
    """Lazily configure Gemini from the environment if not already configured."""
    if not _GEMINI_CONFIGURED:
        configure_gemini()


# --------------------------------------------------------------------------
# Internal helpers
# --------------------------------------------------------------------------

def _empty_canonical() -> pd.DataFrame:
    """Return an empty DataFrame with exactly the canonical four columns."""
    return pd.DataFrame(columns=CANONICAL_COLUMNS)


def _ensure_canonical(df: pd.DataFrame) -> pd.DataFrame:
    """Guarantee the DataFrame has exactly the four canonical columns, in order."""
    for col in CANONICAL_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    return df[CANONICAL_COLUMNS].copy()


def _extract_json_array(text: str) -> str:
    """Strip ```json``` code fences and isolate the first JSON array in the response."""
    if not text:
        return "[]"
    cleaned = text.strip()
    fence = re.match(
        r"^```(?:json)?\s*(.*?)\s*```$",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fence:
        cleaned = fence.group(1).strip()
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def _coerce_weight(series: pd.Series) -> pd.Series:
    """Coerce a Weight column to numeric, converting percentage values to decimal
    fractions when most of the non-null entries are greater than 1."""
    s = (
        series.astype(str)
        .str.replace("%", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    s = pd.to_numeric(s, errors="coerce")
    non_null = s.dropna()
    if len(non_null) > 0 and (non_null > 1).mean() > 0.5:
        s = s / 100.0
    return s


def _drop_summary_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Drop obvious non-holding rows such as totals, subtotals and 'Top 10' lines."""
    if df.empty or "Name" not in df.columns:
        return df
    bad_terms = [
        "total", "top 10", "top ten", "cash and derivatives",
        "cash & derivatives", "subtotal", "grand total",
    ]
    name = df["Name"].astype(str).str.lower()
    mask = pd.Series(False, index=df.index)
    for term in bad_terms:
        mask = mask | name.str.contains(term, na=False, regex=False)
    return df.loc[~mask].reset_index(drop=True)


# --------------------------------------------------------------------------
# Gemini-powered parsers
# --------------------------------------------------------------------------

def parse_pdf_with_gemini(file_bytes: bytes) -> pd.DataFrame:
    """Extract individual ETF holdings from a PDF by reading its text with PyPDF2
    and asking Gemini to return a strict JSON array in the canonical schema.
    Returns an empty canonical DataFrame on any failure."""
    _ensure_configured()

    try:
        reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
        pages: list[str] = []
        for page in reader.pages:
            try:
                pages.append(page.extract_text() or "")
            except Exception:
                continue
        text = "\n".join(pages).strip()
    except Exception as exc:
        print(f"[parse_pdf_with_gemini] PDF read error: {exc}", file=sys.stderr)
        return _empty_canonical()

    if not text:
        print("[parse_pdf_with_gemini] No extractable text in PDF.", file=sys.stderr)
        return _empty_canonical()

    if len(text) > MAX_PDF_CHARS:
        text = text[:MAX_PDF_CHARS]

    prompt = f"""You are a financial data extraction engine. The text below is an
ETF (exchange-traded fund) holdings report from an issuer such as Vanguard,
iShares/BlackRock or BetaShares. Extract ONLY individual portfolio holdings.

Strict rules:
- Return a JSON array of objects, with NO commentary, NO markdown, NO code fences.
- Each object must have EXACTLY these keys: "Ticker", "Name", "Weight", "Sector".
- "Weight" must be a decimal fraction in [0, 1] (e.g. 3.42% becomes 0.0342).
- If a value is unknown, use null. Do NOT invent tickers or sectors.
- EXCLUDE any totals, subtotals, "Top 10" lines, fund-level summaries,
  "Cash and derivatives", footnotes, headings or disclaimers.
- One object per individual security.

DOCUMENT TEXT:
\"\"\"
{text}
\"\"\"

Return ONLY the JSON array.
"""

    try:
        model = genai.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(prompt)
        raw = (response.text or "").strip()
    except Exception as exc:
        print(f"[parse_pdf_with_gemini] Gemini API error: {exc}", file=sys.stderr)
        return _empty_canonical()

    try:
        payload = _extract_json_array(raw)
        records = json.loads(payload)
        if not isinstance(records, list):
            return _empty_canonical()
        df = pd.DataFrame(records)
    except Exception as exc:
        print(
            f"[parse_pdf_with_gemini] JSON parse error: {exc}\nRaw: {raw[:500]}",
            file=sys.stderr,
        )
        return _empty_canonical()

    if df.empty:
        return _empty_canonical()

    df = _ensure_canonical(df)
    df["Weight"] = _coerce_weight(df["Weight"])
    df = _drop_summary_rows(df)
    return df.reset_index(drop=True)


def normalize_with_gemini(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Fallback normaliser: ask Gemini to remap an unfamiliar tabular layout into
    the canonical schema when rule-based column mapping is too ambiguous."""
    _ensure_configured()

    if df_raw is None or df_raw.empty:
        return _empty_canonical()

    preview = df_raw.head(MAX_CSV_PREVIEW_ROWS).to_csv(index=False)

    prompt = f"""You are a financial data normaliser. Below is a CSV preview of an
ETF holdings table whose columns may be named arbitrarily (e.g. "% of Fund",
"Market Weight", "Net Assets", "Security Name", "ASX Code").

Map the data into a canonical schema with EXACTLY these keys:
"Ticker", "Name", "Weight", "Sector".

Strict rules:
- Return a JSON array of objects, with NO commentary, NO markdown, NO code fences.
- "Weight" must be a decimal fraction in [0, 1] (e.g. 3.42% becomes 0.0342).
- If a value is unknown for a row, use null. Do NOT invent tickers or sectors.
- EXCLUDE totals, subtotals, "Top 10" lines, "Cash and derivatives",
  fund-level summaries and footnote rows.
- Return one object per individual holding row in the input.

CSV PREVIEW:
\"\"\"
{preview}
\"\"\"

Return ONLY the JSON array.
"""

    try:
        model = genai.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(prompt)
        raw = (response.text or "").strip()
    except Exception as exc:
        print(f"[normalize_with_gemini] Gemini API error: {exc}", file=sys.stderr)
        return _empty_canonical()

    try:
        payload = _extract_json_array(raw)
        records = json.loads(payload)
        if not isinstance(records, list):
            return _empty_canonical()
        df = pd.DataFrame(records)
    except Exception as exc:
        print(
            f"[normalize_with_gemini] JSON parse error: {exc}\nRaw: {raw[:500]}",
            file=sys.stderr,
        )
        return _empty_canonical()

    if df.empty:
        return _empty_canonical()

    df = _ensure_canonical(df)
    df["Weight"] = _coerce_weight(df["Weight"])
    df = _drop_summary_rows(df)
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------
# Rule-based normaliser
# --------------------------------------------------------------------------

_TICKER_KEYS = [
    "ticker", "symbol", "code", "asx code", "security code",
    "bloomberg ticker", "ric", "isin",
]
_NAME_KEYS = [
    "name", "security name", "holding", "asset", "company",
    "issuer name", "description", "holding name",
]
_WEIGHT_KEYS = [
    "weight", "portfolio weight", "market weight", "percentage of fund",
    "% of fund", "% of nav", "net assets", "% of net assets", "% weight",
    "fund weight", "weighting", "weight (%)",
]
_SECTOR_KEYS = [
    "sector", "industry", "gics sector", "gics industry", "gics sub-industry",
]


def _match_column(columns_lower: dict, candidates: list[str]) -> Optional[str]:
    """Return the original column name whose lowercased form best matches any
    candidate key (exact match first, then substring containment)."""
    for cand in candidates:
        for lower, original in columns_lower.items():
            if lower == cand:
                return original
    for cand in candidates:
        for lower, original in columns_lower.items():
            if cand in lower:
                return original
    return None


def normalize_dataframe(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Map an issuer-specific tabular layout into the canonical schema using
    rule-based column matching, falling back to ``normalize_with_gemini`` when
    the columns cannot be mapped with reasonable confidence."""
    if df_raw is None or df_raw.empty:
        return _empty_canonical()

    columns_lower = {str(c).strip().lower(): c for c in df_raw.columns}

    ticker_col = _match_column(columns_lower, _TICKER_KEYS)
    name_col = _match_column(columns_lower, _NAME_KEYS)
    weight_col = _match_column(columns_lower, _WEIGHT_KEYS)
    sector_col = _match_column(columns_lower, _SECTOR_KEYS)

    # Need Weight plus at least one identifier (Ticker or Name) to trust rules.
    if weight_col is None or (ticker_col is None and name_col is None):
        print(
            "[normalize_dataframe] Ambiguous columns; falling back to Gemini.",
            file=sys.stderr,
        )
        return normalize_with_gemini(df_raw)

    out = pd.DataFrame()
    out["Ticker"] = (
        df_raw[ticker_col].astype(str).str.strip()
        if ticker_col else pd.Series([pd.NA] * len(df_raw))
    )
    out["Name"] = (
        df_raw[name_col].astype(str).str.strip()
        if name_col else pd.Series([pd.NA] * len(df_raw))
    )
    out["Weight"] = _coerce_weight(df_raw[weight_col])
    out["Sector"] = (
        df_raw[sector_col].astype(str).str.strip()
        if sector_col else pd.Series([pd.NA] * len(df_raw))
    )

    # Drop rows where both Ticker and Name are blank/NaN.
    placeholders = {"", "nan", "none", "n/a", "na"}
    ticker_blank = (
        out["Ticker"].astype(str).str.strip().str.lower().isin(placeholders)
        | out["Ticker"].isna()
    )
    name_blank = (
        out["Name"].astype(str).str.strip().str.lower().isin(placeholders)
        | out["Name"].isna()
    )
    out = out.loc[~(ticker_blank & name_blank)].reset_index(drop=True)

    out = _drop_summary_rows(out)
    return _ensure_canonical(out).reset_index(drop=True)


# --------------------------------------------------------------------------
# Top-level orchestration
# --------------------------------------------------------------------------

def process_bytes(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Dispatch on file extension (``.csv``, ``.xlsx``/``.xls``, ``.pdf``) and
    return a canonical four-column DataFrame. Returns an empty canonical
    DataFrame on any read or extraction failure."""
    if not file_bytes or not filename:
        return _empty_canonical()

    ext = os.path.splitext(filename)[1].lower()

    try:
        if ext == ".csv":
            df_raw = pd.read_csv(io.BytesIO(file_bytes))
            if df_raw.empty:
                return _empty_canonical()
            return normalize_dataframe(df_raw)

        if ext in (".xlsx", ".xls"):
            df_raw = pd.read_excel(io.BytesIO(file_bytes))
            if df_raw.empty:
                return _empty_canonical()
            return normalize_dataframe(df_raw)

        if ext == ".pdf":
            return parse_pdf_with_gemini(file_bytes)

    except Exception as exc:
        print(f"[process_bytes] Error processing {filename}: {exc}", file=sys.stderr)
        return _empty_canonical()

    print(f"[process_bytes] Unsupported extension: {ext}", file=sys.stderr)
    return _empty_canonical()


def process_file(uploaded_file) -> pd.DataFrame:
    """Wrapper for objects exposing ``.getvalue()`` and ``.name`` attributes,
    such as Streamlit's ``st.file_uploader`` return value."""
    if uploaded_file is None:
        return _empty_canonical()
    return process_bytes(uploaded_file.getvalue(), uploaded_file.name)


def process_file_path(path) -> pd.DataFrame:
    """Convenience wrapper for local-disk inputs (used by the CLI and notebooks)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input file not found: {p}")
    return process_bytes(p.read_bytes(), p.name)


# --------------------------------------------------------------------------
# Command-line entry point
# --------------------------------------------------------------------------

def _cli(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="etf_normalizer",
        description=(
            "Normalise an ETF holdings report (PDF / CSV / Excel) into a "
            "standardised table with columns: Ticker, Name, Weight, Sector."
        ),
    )
    parser.add_argument(
        "input",
        help="Path to the input file (.pdf, .csv, .xlsx, .xls).",
    )
    parser.add_argument(
        "-o", "--output",
        help="Optional path to save the normalised CSV. If omitted, prints to stdout.",
    )
    parser.add_argument(
        "--api-key",
        help="Gemini API key (overrides the GOOGLE_API_KEY environment variable).",
    )
    args = parser.parse_args(argv)

    try:
        configure_gemini(args.api_key)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    df = process_file_path(args.input)

    if df.empty:
        print("No holdings could be extracted.", file=sys.stderr)
        return 1

    if args.output:
        df.to_csv(args.output, index=False)
        print(f"Wrote {len(df)} holdings to {args.output}", file=sys.stderr)
    else:
        df.to_csv(sys.stdout, index=False)

    return 0


if __name__ == "__main__":
    sys.exit(_cli())

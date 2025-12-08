import os
import re
import textwrap
from typing import List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------------------------------------------------------
# 0. ENV + OPTIONAL GEMINI
# -----------------------------------------------------------------------------
load_dotenv()  # Load .env if present

try:
    import google.generativeai as genai
except Exception:
    genai = None  # Gemini not available


# -----------------------------------------------------------------------------
# 1. BASIC APP SETUP
# -----------------------------------------------------------------------------
st.set_page_config(page_title="Emissions Dashboard + Gemini RAG Chat", layout="wide")
st.title("Emissions Dashboard — Streamlit + Gemini (RAG)")

DATA_PATH = "emissions_data.csv"

if not os.path.exists(DATA_PATH):
    uploaded = st.file_uploader("Upload emissions CSV", type=["csv"])
    if uploaded is None:
        st.warning("Place emissions_data.csv in the app folder or upload a CSV.")
        st.stop()
    df = pd.read_csv(uploaded)
else:
    df = pd.read_csv(DATA_PATH)

# -----------------------------------------------------------------------------
# 2. COLUMN DETECTION + YEAR PARSING
# -----------------------------------------------------------------------------
cols_lower = {c.lower(): c for c in df.columns}
colmap = {}

# country
for key in ("country", "nation"):
    if key in cols_lower:
        colmap["country"] = cols_lower[key]
        break

# year OR date / timestamp
if "year" in cols_lower:
    colmap["year"] = cols_lower["year"]
elif "date" in cols_lower:
    colmap["date"] = cols_lower["date"]
elif "timestamp" in cols_lower:
    colmap["date"] = cols_lower["timestamp"]

# sector
for key in ("sector", "industry"):
    if key in cols_lower:
        colmap["sector"] = cols_lower[key]
        break

# value (emissions)
for key in ("value", "co2", "emissions", "emiss", "tons", "tonnes"):
    if key in cols_lower:
        colmap["value"] = cols_lower[key]
        break

# sanity check
if not {"country", "value"}.issubset(set(colmap.keys())):
    st.info("Detected columns: " + ", ".join(df.columns))
    st.error(
        "CSV must contain columns that map to: country, value (emissions). "
        "Optionally year/date/timestamp and sector."
    )
    st.stop()

# rename known non-year/date columns
rename_map = {}
for logical, actual in colmap.items():
    if logical not in ("date", "year") and actual != logical:
        rename_map[actual] = logical
if rename_map:
    df = df.rename(columns=rename_map)

# --- robust year parsing ---
orig_date_col = colmap.get("date", None)

if "year" in colmap and colmap["year"] in df.columns:
    df["year"] = df[colmap["year"]]
else:
    if orig_date_col and orig_date_col in df.columns:
        df["_raw_date_for_year_parse"] = df[orig_date_col].astype(str)

        parsed = pd.to_datetime(df[orig_date_col], errors="coerce", infer_datetime_format=True)
        df["year"] = parsed.dt.year

        # try dayfirst if needed
        if df["year"].isna().sum() > 0:
            parsed2 = pd.to_datetime(
                df[orig_date_col], errors="coerce", dayfirst=True, infer_datetime_format=True
            )
            df.loc[df["year"].isna(), "year"] = parsed2.dt.year

        # regex extraction
        if df["year"].isna().sum() > 0:

            def extract_year_from_text(s: object) -> Optional[int]:
                if not isinstance(s, str):
                    return None
                m = re.search(r"(19|20)\d{2}", s)
                return int(m.group(0)) if m else None

            mask = df["year"].isna()
            df.loc[mask, "year"] = df.loc[mask, "_raw_date_for_year_parse"].apply(
                extract_year_from_text
            )

        # numeric fallback
        if df["year"].isna().sum() > 0:
            maybe_num = pd.to_numeric(df["_raw_date_for_year_parse"], errors="coerce")
            df.loc[df["year"].isna(), "year"] = maybe_num.dropna().astype("Int64")

        df["year"] = pd.to_numeric(df["year"], errors="coerce")
    else:
        if "year" not in df.columns:
            df["year"] = pd.NA

df["year"] = pd.to_numeric(df["year"], errors="coerce")
missing_years = int(df["year"].isna().sum())
total_rows = int(df.shape[0])

if missing_years > 0:
    st.warning(
        f"{missing_years} / {total_rows} row(s) had missing or invalid year. "
        "You can drop or fill them from the sidebar."
    )

    with st.expander("Preview rows with missing year"):
        st.dataframe(df[df["year"].isna()].head(200))

    action = st.sidebar.radio(
        "Missing year handling",
        ("Drop rows with missing year (recommended)", "Fill with median year", "Fill with fixed year"),
        index=0,
    )

    if action == "Fill with fixed year":
        fill_year = st.sidebar.number_input(
            "Fixed year value", min_value=1900, max_value=2100, value=2019
        )
    else:
        fill_year = None

    if st.sidebar.button("Apply year handling"):
        if action.startswith("Drop"):
            df = df.dropna(subset=["year"])
            st.success(f"Dropped {missing_years} rows with missing year.")
        elif action == "Fill with median year":
            med = df["year"].median(skipna=True)
            if np.isnan(med):
                st.error("Cannot compute median year; please check your CSV.")
            else:
                med = int(med)
                df["year"] = df["year"].fillna(med).astype(int)
                st.success(f"Filled missing years with median year = {med}.")
        else:  # fixed
            df["year"] = df["year"].fillna(fill_year).astype(int)
            st.success(f"Filled missing years with fixed value = {fill_year}.")

        if "_raw_date_for_year_parse" in df.columns:
            df = df.drop(columns=["_raw_date_for_year_parse"])
else:
    df["year"] = df["year"].astype(int)
    if "_raw_date_for_year_parse" in df.columns:
        df = df.drop(columns=["_raw_date_for_year_parse"])

# -----------------------------------------------------------------------------
# 3. NORMALIZE OTHER COLUMNS
# -----------------------------------------------------------------------------
if "country" not in df.columns:
    st.error("'country' column missing after mapping; please fix your CSV.")
    st.stop()

if "sector" not in df.columns:
    df["sector"] = "Unknown"

df["country"] = df["country"].astype(str)
df["sector"] = df["sector"].astype(str)
df["value"] = pd.to_numeric(df["value"], errors="coerce").fillna(0.0)

# -----------------------------------------------------------------------------
# 4. SIDEBAR FILTERS
# -----------------------------------------------------------------------------
st.sidebar.header("Filters")

years = sorted(df["year"].dropna().unique().tolist())
if not years:
    st.error("No valid years found after parsing.")
    st.stop()

min_year, max_year = min(years), max(years)
year_range = st.sidebar.slider(
    "Year range", min_value=min_year, max_value=max_year, value=(min_year, max_year)
)

countries = st.sidebar.multiselect(
    "Countries (empty = all)", options=sorted(df["country"].unique()), default=[]
)
sectors = st.sidebar.multiselect(
    "Sectors (empty = all)", options=sorted(df["sector"].unique()), default=[]
)

df_filtered = df[(df["year"] >= year_range[0]) & (df["year"] <= year_range[1])]
if countries:
    df_filtered = df_filtered[df_filtered["country"].isin(countries)]
if sectors:
    df_filtered = df_filtered[df_filtered["sector"].isin(sectors)]

# -----------------------------------------------------------------------------
# 5. MAIN LAYOUT: VISUALS + RAG CHAT
# -----------------------------------------------------------------------------
col1, col2 = st.columns([2, 1])

# ----- 5A. VISUALIZATIONS ----------------------------------------------------
with col1:
    st.subheader("Visualizations")

    if df_filtered.empty:
        st.error("No data for the selected filters.")
    else:
        # Time series: total emissions over time
        ts = df_filtered.groupby("year")["value"].sum().reset_index()
        fig_ts = px.line(
            ts,
            x="year",
            y="value",
            title="Total emissions over time (filtered)",
            labels={"value": "Emissions", "year": "Year"},
        )
        st.plotly_chart(fig_ts, use_container_width=True)

        # Sector breakdown for selected year
        sel_year = st.selectbox(
            "Select year for sector breakdown",
            options=sorted(df_filtered["year"].unique()),
            index=len(sorted(df_filtered["year"].unique())) - 1,
        )
        by_sector = (
            df_filtered[df_filtered["year"] == sel_year]
            .groupby("sector")["value"]
            .sum()
            .reset_index()
            .sort_values("value", ascending=False)
        )
        fig_sec = px.bar(
            by_sector,
            x="sector",
            y="value",
            title=f"Sector breakdown — {sel_year}",
            labels={"value": "Emissions", "sector": "Sector"},
        )
        st.plotly_chart(fig_sec, use_container_width=True)

        # Top N countries
        top_n = st.number_input(
            "Top N countries by emissions (for selected years)",
            min_value=3,
            max_value=30,
            value=10,
        )
        by_country = (
            df_filtered.groupby("country")["value"]
            .sum()
            .reset_index()
            .sort_values("value", ascending=False)
            .head(top_n)
        )
        fig_country = px.bar(
            by_country,
            x="country",
            y="value",
            title=f"Top {top_n} countries (filtered years)",
            labels={"value": "Emissions", "country": "Country"},
        )
        st.plotly_chart(fig_country, use_container_width=True)


# ----- 5B. RAG CHAT ----------------------------------------------------------
with col2:
    st.subheader("RAG Chat (ask questions about the dataset or emissions)")

    st.markdown(
        "Optional: put API keys in `.env`:\n"
        "- `GEMINI_API_KEY`\n"
        "- `GOOGLE_API_KEY`, `GOOGLE_CX`\n\n"
        "Without keys: chat uses only the dataset.\n"
        "With Google keys: it also shows web snippets.\n"
        "With Gemini key: it can generate a natural-language answer."
    )

    GEMINI_KEY = os.getenv("GEMINI_API_KEY", "").strip()
    GOOGLE_KEY = os.getenv("GOOGLE_API_KEY", "").strip()
    GOOGLE_CX = os.getenv("GOOGLE_CX", "").strip()

    if GEMINI_KEY and genai is None:
        st.warning(
            "Gemini client (google.generativeai) not installed; Gemini answers will be disabled."
        )

    question = st.text_input(
        "Ask a question (e.g. 'Which sector emitted most in 2019 globally?')"
    )
    top_k = st.slider(
        "RAG retrieval: number of supporting rows", min_value=1, max_value=10, value=3
    )
    top_web = st.slider(
        "Number of web search results to fetch for grounding (requires GOOGLE_API_KEY + GOOGLE_CX)",
        min_value=0,
        max_value=5,
        value=0,
    )

    # Use current filtered data for chat; if empty, fall back to full df
    df_chat = df_filtered if not df_filtered.empty else df

    # Build corpus snippets from the dataset
    df_corpus = df_chat.copy()
    df_corpus["snippet"] = df_corpus.apply(
        lambda r: (
            f"Country: {r['country']}; "
            f"Year: {r['year']}; "
            f"Sector: {r['sector']}; "
            f"Value: {r['value']}"
        ),
        axis=1,
    )
    corpus_texts = df_corpus["snippet"].tolist()

    # -------------------------------------------------------------------------
    # Web search helper
    # -------------------------------------------------------------------------
    def google_search_snippets(
        q: str,
        num: int = 3,
        api_key: Optional[str] = None,
        cx: Optional[str] = None,
    ) -> List[str]:
        if not api_key or not cx or num <= 0:
            return []
        url = "https://www.googleapis.com/customsearch/v1"
        params = {"key": api_key, "cx": cx, "q": q, "num": max(1, min(10, num))}
        try:
            r = requests.get(url, params=params, timeout=10)
            data = r.json()
            items = data.get("items", [])
            snippets: List[str] = []
            for it in items:
                title = it.get("title", "")
                snippet = it.get("snippet", "")
                link = it.get("link", "")
                snippets.append(f"{title} — {snippet} ({link})")
            return snippets
        except Exception as e:
            st.error(f"Google Custom Search failed: {e}")
            return []

    # -------------------------------------------------------------------------
    # Local question parsing for numeric answers
    # -------------------------------------------------------------------------
    def local_dataset_answer(q: str, df_scope: pd.DataFrame) -> Optional[str]:
        """Return a string answer or None if not understood."""
        q_lower = q.lower()

        # 1) Which sector emitted most ... ?
        if "which sector" in q_lower and "most" in q_lower:
            agg = (
                df_scope.groupby("sector")["value"]
                .sum()
                .reset_index()
                .sort_values("value", ascending=False)
            )
            if agg.empty:
                return "No data available for the current filters."
            top_row = agg.iloc[0]
            return (
                f"Sector with highest emissions in the current filters: "
                f"**{top_row['sector']}** — {top_row['value']:.4f}."
            )

        # 2) Which country emitted most ... ?
        if "which country" in q_lower and "most" in q_lower:
            agg = (
                df_scope.groupby("country")["value"]
                .sum()
                .reset_index()
                .sort_values("value", ascending=False)
            )
            if agg.empty:
                return "No data available for the current filters."
            top_row = agg.iloc[0]
            return (
                f"Country with highest emissions in the current filters: "
                f"**{top_row['country']}** — {top_row['value']:.4f}."
            )

        # 3) total emissions in COUNTRY between YEAR1 and YEAR2
        m = re.search(
            r"total emissions in ([a-zA-Z &]+) (between|from) (\d{4}) (and|to) (\d{4})",
            q_lower,
        )
        if m:
            country = m.group(1).strip().title()
            y1 = int(m.group(3))
            y2 = int(m.group(5))
            sub = df_scope[
                (df_scope["country"].str.lower() == country.lower())
                & (df_scope["year"] >= y1)
                & (df_scope["year"] <= y2)
            ]
            total = sub["value"].sum()
            return (
                f"Total emissions in **{country}** between **{y1}** and **{y2}** "
                f"(within current filters): **{total:.4f}**."
            )

        # 4) total emissions in COUNTRY in YEAR
        m = re.search(
            r"total emissions in ([a-zA-Z &]+) (in|for) (\d{4})",
            q_lower,
        )
        if m:
            country = m.group(1).strip().title()
            year = int(m.group(3))
            sub = df_scope[
                (df_scope["country"].str.lower() == country.lower())
                & (df_scope["year"] == year)
            ]
            total = sub["value"].sum()
            return (
                f"Total emissions in **{country}** in **{year}** "
                f"(within current filters): **{total:.4f}**."
            )

        # 5) global total emissions between YEAR1 and YEAR2
        # allow wording like: "total global emissions between 2019 and 2023"
        m = re.search(
            r"total(?: global)? emissions (between|from) (\d{4}) (and|to) (\d{4})",
            q_lower,
        )
        if m:
            y1 = int(m.group(2))
            y2 = int(m.group(4))
            sub = df_scope[(df_scope["year"] >= y1) & (df_scope["year"] <= y2)]
            total = sub["value"].sum()
            return (
                f"Global total emissions between **{y1}** and **{y2}** "
                f"(within current filters): **{total:.4f}**."
            )

        # 6) global total emissions in YEAR
        # allow "total emissions in 2020" and "total global emissions in 2020"
        m = re.search(r"total(?: global)? emissions (in|for) (\d{4})", q_lower)
        if m:
            year = int(m.group(2))
            sub = df_scope[df_scope["year"] == year]
            total = sub["value"].sum()
            return (
                f"Global total emissions in **{year}** "
                f"(within current filters): **{total:.4f}**."
            )

        # 7) Which sectors are responsible for most of the growth in emissions globally?
        #    Simple heuristic: compare earliest vs latest year by sector.
        if "sector" in q_lower and "growth" in q_lower:
            years_scope = sorted(df_scope["year"].dropna().unique().tolist())
            if len(years_scope) < 2:
                return "Not enough years in the current filters to analyze growth by sector."
            y_start, y_end = years_scope[0], years_scope[-1]

            start = (
                df_scope[df_scope["year"] == y_start]
                .groupby("sector")["value"]
                .sum()
                .reset_index()
                .rename(columns={"value": "start_value"})
            )
            end = (
                df_scope[df_scope["year"] == y_end]
                .groupby("sector")["value"]
                .sum()
                .reset_index()
                .rename(columns={"value": "end_value"})
            )

            merged = start.merge(end, on="sector", how="outer").fillna(0.0)
            merged["growth"] = merged["end_value"] - merged["start_value"]
            merged = merged.sort_values("growth", ascending=False)

            top_k_growth = 3
            top_growth = merged.head(top_k_growth)

            if top_growth.empty:
                return "Unable to compute sector growth with the current filters."

            lines = [
                f"Comparing **{y_start}** to **{y_end}**, sectors with the largest increase in emissions are:"
            ]
            for _, row in top_growth.iterrows():
                lines.append(
                    f"- **{row['sector']}**: growth of {row['growth']:.4f} "
                    f"(from {row['start_value']:.4f} to {row['end_value']:.4f})"
                )
            return "\n".join(lines)

        return None  # unknown pattern

    # -------------------------------------------------------------------------
    # MAIN ASK BUTTON
    # -------------------------------------------------------------------------
    if st.button("Ask") and question.strip():
        # 1) optional web grounding
        web_snippets: List[str] = []
        if top_web > 0 and GOOGLE_KEY and GOOGLE_CX:
            with st.spinner("Fetching web results for grounding..."):
                web_snippets = google_search_snippets(
                    question, num=top_web, api_key=GOOGLE_KEY, cx=GOOGLE_CX
                )
                if web_snippets:
                    st.markdown("**Web snippets fetched:**")
                    for i, s in enumerate(web_snippets):
                        st.write(f"{i + 1}. {s}")

        # 2) combined corpus (dataset + web)
        combined_texts = corpus_texts + web_snippets

        # 3) TF-IDF retrieval (single vectorizer to avoid dimension issues)
        from sklearn.feature_extraction.text import TfidfVectorizer

        with st.spinner("Embedding question and retrieving top rows..."):
            vec = TfidfVectorizer(max_features=512)
            combined_embeddings = vec.fit_transform(combined_texts).toarray().astype(float)
            q_emb = vec.transform([question]).toarray().astype(float)

            sims = cosine_similarity(q_emb, combined_embeddings)[0]
            top_idx = sims.argsort()[::-1][:top_k]
            supporting = [combined_texts[i] for i in top_idx]

            st.markdown("**Top supporting passages (retrieved):**")
            for i, s in enumerate(supporting):
                st.write(f"{i + 1}. {s}")

        # 4) Gemini answer (optional)
        used_local_fallback = False
        if GEMINI_KEY and genai is not None:
            try:
                genai.configure(api_key=GEMINI_KEY)
                # Default model (can override via GEMINI_MODEL)
                model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
                model = genai.GenerativeModel(model_name)

                prompt = textwrap.dedent(
                    f"""You are a helpful assistant helping with a CO₂ emissions dataset.

Use the context passages below to answer the user's question.
Each passage is one row from the dataset or a web snippet.

Context passages:
{chr(10).join(['- ' + x for x in supporting])}

Provide a concise answer in Markdown. At the end, list which context lines
you used as citations (by their index 1..{len(supporting)}).

Question: {question}
"""
                )

                response = model.generate_content(prompt)
                answer_text = getattr(response, "text", None) or str(response)

                st.markdown("**Gemini answer:**")
                st.write(answer_text)
            except Exception as e:
                st.error(f"Gemini generation failed: {e}")
                used_local_fallback = True
        else:
            used_local_fallback = True

        # 5) Local dataset-based numeric answer (fallback or complement)
        if used_local_fallback:
            st.markdown("**Local answer (dataset-based)**")
            ans = local_dataset_answer(question, df_chat)
            if ans is not None:
                st.write(ans)
            else:
                st.write(
                    "I couldn't parse that question for a numeric dataset-only answer. "
                    "Examples I understand:\n"
                    "- 'Which sector emitted most in 2019 globally?'\n"
                    "- 'Total emissions in India between 2019 and 2020'\n"
                    "- 'Total emissions in India in 2020'\n"
                    "- 'Total global emissions between 2019 and 2023'"
                )

# -----------------------------------------------------------------------------
# 6. SUMMARY + PREVIEW + DOWNLOAD
# -----------------------------------------------------------------------------
st.markdown("---")
st.markdown("### Quick dataset summary")

col_a, col_b, col_c = st.columns(3)
with col_a:
    st.metric("Total rows (after parsing)", df.shape[0])
    st.metric("Unique countries", df["country"].nunique())
with col_b:
    st.metric("Year range", f"{df['year'].min()} — {df['year'].max()}")
    st.metric("Unique sectors", df["sector"].nunique())
with col_c:
    total_em = df["value"].sum()
    st.metric("Total emissions (sum)", f"{total_em:,.4f}")

st.markdown("**Top 5 countries by total emissions (all years)**")
top5 = (
    df.groupby("country")["value"]
    .sum()
    .reset_index()
    .sort_values("value", ascending=False)
    .head(5)
)
st.table(top5)


@st.cache_data
def convert_df_to_csv(df_in: pd.DataFrame) -> bytes:
    return df_in.to_csv(index=False).encode("utf-8")


csv_bytes = convert_df_to_csv(df_filtered if not df_filtered.empty else df)
st.download_button(
    label="Download filtered CSV",
    data=csv_bytes,
    file_name="emissions_filtered.csv",
    mime="text/csv",
)

st.markdown("### Dataset preview")
st.dataframe(df.head(200))
st.markdown(
    "**Credits & notes:** Data loaded from `emissions_data.csv`. "
    "When using Gemini or Google APIs, be mindful of API costs and rate limits."
)

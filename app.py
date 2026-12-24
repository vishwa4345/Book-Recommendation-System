"""BOOK RECOMMENDATION WORKBENCH — FULL UI/UX APPLICATION

HOW TO READ THIS CODE
0. Setup and theme: Streamlit config, local image and modern CSS.
1. Data layer: load trusted precomputed artifacts and benchmark data.
2. Recommendation serving: merge existing signals or choose an existing
   model/architecture, exclude seen items and format the original ranks.
3. Model reference: describe 10 models, 5 families, 5 architectures and
   visualize actual offline metrics from the benchmark CSV.
4. Results presentation: cover art, rating provenance, filters, CSV export.
5. Page routing: Discover, Model & Architecture Lab and Benchmark Insights.

The application serves saved model results, not model training.
No ranking algorithm, existing score weight, or model artifact is changed.
Background artwork is read from the same directory as this script.
"""
import json
import os
import pickle
import html
import re
import time
from pathlib import Path
from urllib.parse import urlparse

try:
    import plotly.express as px
    import plotly.graph_objects as go
except ImportError:
    px = go = None
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Book Recommendation System | Workbench",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

ARTIFACT_DIR = os.path.dirname(os.path.abspath(__file__))

# ================================================================
# BACKGROUND IMAGE CONFIGURATION (presentation only)
# ================================================================
# Set this to the exact image filename in the same folder as app.py.
# The folder is determined from __file__, so Windows CMD's current
# directory does not affect image loading.
BACKGROUND_FILENAME = "genre_background.png"
SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}

def get_background_image():
    """Locate a valid local background and return its Path and filename."""
    directory = Path(ARTIFACT_DIR)
    preferred = directory / BACKGROUND_FILENAME
    candidates = [preferred]
    # Allow common alternate background filenames/extensions.
    for item in sorted(directory.iterdir(), key=lambda path: path.name.casefold()):
        if (item.is_file() and item.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
                and item.stem.casefold().replace("-", "_").replace(" ", "_")
                in {"genre_background", "background", "application_background"}):
            if item not in candidates:
                candidates.append(item)
    # If there is exactly one image in the project folder, use it as a fallback.
    images = [item for item in directory.iterdir()
              if item.is_file() and item.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES]
    if len(images) == 1 and images[0] not in candidates:
        candidates.append(images[0])

    for image_path in candidates:
        try:
            if not image_path.is_file():
                continue
            raw = image_path.read_bytes()
            # Validate the file format before embedding it in the browser.
            if raw.startswith(b"\x89PNG\r\n\x1a\n"):
                mime_type = "image/png"
            elif raw.startswith(b"\xff\xd8\xff"):
                mime_type = "image/jpeg"
            elif raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
                mime_type = "image/webp"
            else:
                continue
            # Return the actual local file. Streamlit's native image widget
            # serves this file to the browser via its own image media endpoint.
            # This avoids oversized data URLs and CSS variable sanitization.
            return image_path, image_path.name
        except OSError:
            continue
    # No background found: keep the dark gradient and show a sidebar warning.
    return None, None

def apply_theme():
    """Inject CSS for all three pages, including the full-page and hero backgrounds."""
    background_path, background_filename = get_background_image()
    css = """
<style>
:root {--ink:#f4f7fc;--muted:#aebed2;--teal:#45e0c3;--panel:#152338;--line:#30445f;}
/* Use a native Streamlit image, not a base64 CSS background.
   The keyed container becomes a fixed wallpaper layer behind the content.
   If a browser/version does not support these selectors, the native image
   remains visible in normal page flow instead of disappearing. */
.stApp,[data-testid="stAppViewContainer"] {
    background:#0a1424!important;
    color:#f4f7fc;
}
[data-testid="stMain"],[data-testid="stAppViewContainer"] .main {
    position:relative!important;
    isolation:isolate!important;
    background:transparent!important;
}
[data-testid="stMainBlockContainer"],[data-testid="stAppViewContainer"] .main .block-container {
    background:transparent!important;
}
.st-key-genre_background_layer {
    position:fixed!important;
    inset:0!important;
    width:100vw!important;
    height:100vh!important;
    max-width:none!important;
    max-height:none!important;
    overflow:hidden!important;
    z-index:-1!important;
    pointer-events:none!important;
    margin:0!important;
    padding:0!important;
    background:#0a1424;
}
.st-key-genre_background_layer [data-testid="stImage"],
.st-key-genre_background_layer [data-testid="stImageContainer"] {
    width:100vw!important;
    height:100vh!important;
    max-width:none!important;
    max-height:none!important;
    overflow:hidden!important;
    padding:0!important;
    margin:0!important;
}
.st-key-genre_background_layer img {
    position:fixed!important;
    inset:0!important;
    width:100vw!important;
    height:100vh!important;
    max-width:none!important;
    max-height:none!important;
    object-fit:cover!important;
    object-position:center center!important;
    filter:brightness(.85);
    display:block!important;
    opacity:1!important;
}
.st-key-genre_background_layer::after {
    content:"";
    position:absolute;
    inset:0;
    background:linear-gradient(100deg,rgba(5,14,28,.30),rgba(5,14,28,.08));
    pointer-events:none;
}
[data-testid="stSidebar"] {background:rgba(13,25,42,.96);border-right:1px solid #2c4158;}
[data-testid="stHeader"] {background:rgba(10,20,36,.70);}
[data-testid="stAppViewContainer"] .main .block-container,.block-container {max-width:1440px;padding-top:2.2rem;padding-bottom:3rem;}
h1,h2,h3,h4,p,label,[data-testid="stWidgetLabel"] p,[data-testid="stMarkdownContainer"] p {color:var(--ink);}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p {color:var(--muted);}
[data-testid="stMetric"] {background:#15253b;border:1px solid var(--line);padding:16px;border-radius:15px;}
[data-testid="stMetricValue"] {color:var(--teal);font-weight:700;}
[data-testid="stMetricLabel"] p {color:var(--muted);}
[data-testid="stExpander"] {border:1px solid var(--line);border-radius:12px;background:#142238;}
[data-testid="stDataFrame"] {border:1px solid var(--line);border-radius:12px;overflow:hidden;}
.stButton button,.stDownloadButton button {border-radius:9px;font-weight:650;}
.stButton button[kind="primary"],.stDownloadButton button[kind="primary"] {background:#117d77;color:white;border:none;}
.stTabs [data-baseweb="tab-list"] {gap:6px;flex-wrap:wrap;}
.stTabs [data-baseweb="tab"] {color:#c6d7e9;padding:10px 13px;white-space:normal;}
.stTabs [aria-selected="true"] {color:#45e0c3;border-bottom-color:#45e0c3!important;}
[data-baseweb="select"] > div,[data-baseweb="input"] > div {background:#172a41;color:#f4f7fc;border-color:#30445f;}
[data-baseweb="select"] input,[data-baseweb="input"] input {color:#f4f7fc;}
.hero {border:1px solid #3a516b;border-radius:22px;padding:30px 32px;margin-bottom:22px;min-height:300px;display:flex;flex-direction:column;justify-content:center;background:linear-gradient(90deg,rgba(8,18,34,.84),rgba(8,18,34,.34))!important;}
.hero h1 {font-size:clamp(1.9rem,4vw,3.2rem);line-height:1.06;margin:0 0 12px;font-weight:790;color:#fff;letter-spacing:-.04em;}
.hero p {font-size:1.03rem;color:#d6e5f6;max-width:650px;margin:0;line-height:1.55;}
.hero-eyebrow {font-size:.72rem;letter-spacing:.15em;text-transform:uppercase;font-weight:800;color:#6ce6d0;margin-bottom:13px;}
.route {border-left:4px solid #42d8be;background:#14283d;padding:12px 15px;border-radius:9px;color:#eaf6fd;margin:8px 0 12px;overflow-wrap:anywhere;}
.route small {color:#aec4d8;}
.book-grid {display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:16px;margin:14px 0 18px;}
.book-card {overflow:hidden;background:#16263c;border:1px solid #344962;border-radius:15px;display:flex;flex-direction:column;min-width:0;}
.book-cover {height:205px;position:relative;overflow:hidden;display:flex;align-items:center;justify-content:center;background:linear-gradient(145deg,#1a334f,#132238);}
.cover-placeholder {width:104px;height:146px;border:1px solid #7190ac;border-left:7px solid #557b98;border-radius:4px 10px 10px 4px;background:linear-gradient(135deg,#244c64,#263547);display:flex;flex-direction:column;justify-content:center;padding:11px;text-align:center;color:#cfddef;font-size:.9rem;font-weight:650;overflow:hidden;}
.cover-image {position:absolute;inset:12px;background-size:contain;background-position:center;background-repeat:no-repeat;z-index:1;}
.book-rank {position:absolute;left:9px;top:9px;background:#0b1527e8;color:#fff;padding:4px 9px;border-radius:7px;font-size:.76rem;font-weight:750;z-index:2;}
.book-info {padding:14px;flex:1;display:flex;flex-direction:column;}
.book-title {font-weight:750;font-size:1.03rem;line-height:1.35;color:#f7fbff;overflow-wrap:anywhere;}
.book-author {color:#a9bed3;font-size:.85rem;margin-top:5px;overflow-wrap:anywhere;}
.book-meta {color:#a9bed3;font-size:.76rem;margin-top:8px;overflow-wrap:anywhere;}
.rating {color:#ffd483;background:#4a392e;font-size:.85rem;padding:5px 8px;border-radius:7px;align-self:flex-start;margin-top:12px;}
.book-reason {font-size:.76rem;color:#9fe1d4;border-top:1px solid #344962;margin-top:12px;padding-top:9px;overflow-wrap:anywhere;}
.flow {display:flex;align-items:stretch;gap:7px;flex-wrap:wrap;margin:12px 0 18px;}
.flow-step {flex:1;min-width:115px;border:1px solid #3a576f;border-top:3px solid #45e0c3;border-radius:10px;background:#17283e;color:#f1f6fd;padding:14px 10px;display:flex;align-items:center;justify-content:center;text-align:center;font-size:.86rem;font-weight:600;}
.flow-arrow {align-self:center;color:#7dcabd;font-size:1.2rem;}
.metric-note {color:#aebed2;font-size:.84rem;}
@media(max-width:650px){.hero{padding:22px;min-height:220px}.book-grid{grid-template-columns:repeat(2,minmax(0,1fr));gap:9px}.book-info{padding:10px}.book-cover{height:150px}.flow-step{min-width:100px}.flow-arrow{display:none}}
@media(max-width:380px){.book-grid{grid-template-columns:1fr}}
</style>
"""
    # A small style block is injected independently of the image bytes.
    if hasattr(st, "html"):
        st.html(css)
    else:
        st.markdown(css, unsafe_allow_html=True)

    if background_path is not None:
        # Keyed Streamlit containers expose a stable st-key-* CSS class.
        # A genuine native image element serves the wallpaper to the browser.
        try:
            wallpaper = st.container(key="genre_background_layer")
        except TypeError:
            # Older Streamlit versions: show artwork as a normal banner.
            wallpaper = st.container()
        with wallpaper:
            st.image(str(background_path), use_container_width=True)
    return background_filename

BACKGROUND_LOADED = apply_theme()


# --- 1. Cached Artifact Loaders ---
# Cache large datasets and model outputs across Streamlit reruns. The seven
# pickle files are the existing project's artifacts; only load files you trust.
# The benchmark CSV is optional and can be opened without recommendation files.
@st.cache_resource
def load_artifacts():
    with open(os.path.join(ARTIFACT_DIR, "book_lookup.pkl"), "rb") as f:
        book_df = pickle.load(f)
    with open(os.path.join(ARTIFACT_DIR, "user_liked_books.pkl"), "rb") as f:
        liked_map = pickle.load(f)
    with open(os.path.join(ARTIFACT_DIR, "train_seen_map.pkl"), "rb") as f:
        seen_map = pickle.load(f)
    with open(os.path.join(ARTIFACT_DIR, "precomputed_user_top50.pkl"), "rb") as f:
        default_top50 = pickle.load(f)
    with open(os.path.join(ARTIFACT_DIR, "global_fallback_top50.pkl"), "rb") as f:
        global_top50 = pickle.load(f)
    with open(os.path.join(ARTIFACT_DIR, "precomputed_by_model_top50.pkl"), "rb") as f:
        by_model_top50 = pickle.load(f)
    with open(os.path.join(ARTIFACT_DIR, "demo_lookup_top50.pkl"), "rb") as f:
        demo_top50 = pickle.load(f)

    sim_path = os.path.join(ARTIFACT_DIR, "live_similar_map.pkl")
    live_sim = pickle.load(open(sim_path, "rb")) if os.path.exists(sim_path) else {}

    cfg_path = os.path.join(ARTIFACT_DIR, "project_config.json")
    cfg = json.load(open(cfg_path, "r", encoding="utf-8")) if os.path.exists(cfg_path) else {}

    bench_path = os.path.join(ARTIFACT_DIR, "benchmark_10_models.csv")
    bench_df = None  # Loaded separately by the UI.

    book_clean = book_df.drop_duplicates(subset=["ISBN"]).copy()
    book_clean["ISBN"] = book_clean["ISBN"].astype(str).str.strip()

    # Merge full Books.csv if present in artifact or parent directory so missing ISBNs resolve to real titles/authors
    full_books_path = None
    for candidate in [
        os.path.join(ARTIFACT_DIR, "Books.csv"),
        os.path.join(os.path.dirname(ARTIFACT_DIR), "Books.csv"),
    ]:
        if os.path.exists(candidate):
            full_books_path = candidate
            break

    if full_books_path:
        raw_books = pd.read_csv(
            full_books_path,
            sep=";",
            on_bad_lines="skip",
            encoding="latin-1",
            low_memory=False,
        )
        if "ISBN" in raw_books.columns and "Book-Title" in raw_books.columns:
            raw_books["ISBN"] = raw_books["ISBN"].astype(str).str.strip()
            extra_books = raw_books[~raw_books["ISBN"].isin(book_clean["ISBN"])].copy()
            if "Year-Of-Publication" in extra_books.columns and "Year_clean" not in extra_books.columns:
                extra_books["Year_clean"] = pd.to_numeric(extra_books["Year-Of-Publication"], errors="coerce")
            book_clean = pd.concat([book_clean, extra_books], ignore_index=True).drop_duplicates(subset=["ISBN"])

    # Clean title/author strings so blank/NaN values never display as unknown
    book_clean["Book-Title"] = book_clean["Book-Title"].fillna("").astype(str).str.strip()
    book_clean["Book-Author"] = book_clean["Book-Author"].fillna("").astype(str).str.strip()
    book_clean = book_clean[
        (book_clean["Book-Title"] != "")
        & (book_clean["Book-Title"].str.lower() != "unknown")
        & (book_clean["Book-Author"] != "")
        & (book_clean["Book-Author"].str.lower() != "unknown")
    ].copy()

    book_idx = book_clean.set_index("ISBN")

    # Build full deduplicated author list (ranked by book count so popular authors appear first, with ALL authors included)
    author_counts = book_clean["Book-Author"].value_counts()
    all_authors = author_counts.index.tolist()

    # Build full catalog dropdown options for One Book (ranked by user rating count first so well-known books appear at top)
    liked_counts = {}
    for _, items in liked_map.items():
        for isbn, _ in items:
            s_isbn = str(isbn).strip()
            liked_counts[s_isbn] = liked_counts.get(s_isbn, 0) + 1

    book_clean["_pop"] = book_clean["ISBN"].map(liked_counts).fillna(0)
    books_sorted = book_clean.sort_values(by=["_pop", "Book-Title"], ascending=[False, True])
    all_book_options = {
        f"{r['Book-Title']} — {r['Book-Author']} ({r['ISBN']})": r["ISBN"]
        for _, r in books_sorted.iterrows()
    }

    return {
        "book_df": book_clean,
        "book_idx": book_idx,
        "liked_map": liked_map,
        "seen_map": seen_map,
        "default_top50": default_top50,
        "global_top50": global_top50,
        "by_model_top50": by_model_top50,
        "demo_top50": demo_top50,
        "live_sim": live_sim,
        "cfg": cfg,
        "bench_df": bench_df,
        "all_authors": all_authors,
        "all_book_options": all_book_options,
    }

REQUIRED_ARTIFACTS = [
    "book_lookup.pkl", "user_liked_books.pkl", "train_seen_map.pkl",
    "precomputed_user_top50.pkl", "global_fallback_top50.pkl",
    "precomputed_by_model_top50.pkl", "demo_lookup_top50.pkl",
]
missing_artifacts = [name for name in REQUIRED_ARTIFACTS if not Path(ARTIFACT_DIR, name).is_file()]
artifact_error = None
if not missing_artifacts:
    try:
        data = dict(load_artifacts())
    except Exception as exc:
        artifact_error = f"{type(exc).__name__}: {exc}"
if missing_artifacts or artifact_error:
    data = {
        "book_df": pd.DataFrame(columns=["ISBN", "Book-Title", "Book-Author", "Year_clean"]),
        "book_idx": pd.DataFrame(columns=["ISBN", "Book-Title", "Book-Author", "Year_clean"]).set_index("ISBN"),
        "liked_map": {}, "seen_map": {}, "default_top50": {}, "global_top50": [],
        "by_model_top50": {}, "demo_top50": {}, "live_sim": {}, "cfg": {},
        "all_authors": [], "all_book_options": {},
    }
ARTIFACTS_READY = not missing_artifacts and artifact_error is None
# Benchmark is read separately so the analysis page can be used without pickle files.
# Include the file modification time in the cache key so a changed benchmark
# CSV automatically receives a fresh read.
@st.cache_data
def read_benchmark(path, modified):
    return pd.read_csv(path)

benchmark_path = Path(ARTIFACT_DIR, "benchmark_10_models.csv")
benchmark_error = None
try:
    data["bench_df"] = read_benchmark(str(benchmark_path), benchmark_path.stat().st_mtime_ns) if benchmark_path.is_file() else None
except Exception as exc:
    benchmark_error = f"{type(exc).__name__}: {exc}"
    data["bench_df"] = None
book_idx = data["book_idx"]
book_df = data["book_df"]
known_isbns = set(book_idx.index)

MODEL_LABELS = {
    "M1": "Family 1 | M1: Bayesian Popularity",
    "M2": "Family 1 | M2: Demographic Popularity",
    "M3": "Family 2 | M3: TF-IDF Metadata",
    "M4": "Family 2 | M4: Author & Era Boosted",
    "M5": "Family 3 | M5: Item-KNN",
    "M6": "Family 3 | M6: User-KNN",
    "M7": "Family 4 | M7: TruncatedSVD",
    "M8": "Family 4 | M8: Hybrid Ensemble (Primary)",
    "M9": "Family 5 | M9: NCF (MLP)",
    "M10": "Family 5 | M10: Dense Metadata Emb",
}

ARCH_LABELS = {
    "opt1": "Option 1: 3-Tier Cascade Fallback (M8 -> M2 -> M1)",
    "opt2": "Option 2: Two-Stage Retrieval + Reranking (M4+M5 -> M8)",
    "opt3": "Option 3: Interactive Mode-Switcher (M1..M10 Lab)",
    "opt4": "Option 4: Diversity & Coverage-Boosted Hybrid (M8 + Author Cap)",
    "opt5": "Option 5: Precomputed Offline Lookup + Live Cold-Start Scoring",
}

RATING_COL = None
for col_candidate in ["avg_rating", "bayesian_score", "mean_rating", "Book-Rating", "rating"]:
    if col_candidate in book_df.columns:
        RATING_COL = col_candidate
        break

isbn_rating_sums, isbn_rating_counts = {}, {}
for _, items in data["liked_map"].items():
    for isbn, rt in items:
        s_isbn = str(isbn).strip()
        try:
            val = float(rt)
            isbn_rating_sums[s_isbn] = isbn_rating_sums.get(s_isbn, 0.0) + val
            isbn_rating_counts[s_isbn] = isbn_rating_counts.get(s_isbn, 0) + 1
        except (TypeError, ValueError):
            pass

# Retrieve the catalog's existing rating/score; if missing, use the original
# liked-book mean fallback. Neither value is a predicted relevance probability.
def get_book_rating_score(isbn):
    if RATING_COL and isbn in book_idx.index:
        row = book_idx.loc[isbn]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        val = row.get(RATING_COL)
        if pd.notna(val):
            try:
                return float(val)
            except (TypeError, ValueError):
                pass
    if isbn in isbn_rating_counts and isbn_rating_counts[isbn] > 0:
        return isbn_rating_sums[isbn] / isbn_rating_counts[isbn]
    return None

# --- 2. Core Helper Functions ---
# Core serving: ISBN lookup, observed rating, demographic selection, original
# rank accumulation and author-cap filtering. Results keep their original rank.
def format_recs_df(isbn_list, top_n=10):
    rows = []
    rank = 1
    for raw_isbn in isbn_list:
        isbn = str(raw_isbn).strip()
        if isbn not in book_idx.index:
            continue
        rec = book_idx.loc[isbn]
        if isinstance(rec, pd.DataFrame):
            rec = rec.iloc[0]
        title = str(rec.get("Book-Title", "")).strip()
        author = str(rec.get("Book-Author", "")).strip()
        if not title or title.lower() == "unknown" or not author or author.lower() == "unknown":
            continue
        rt_val = get_book_rating_score(isbn)
        rows.append({
            "Rank": rank,
            "ISBN": isbn,
            "Book-Title": title,
            "Book-Author": author,
            "Year": int(rec["Year_clean"]) if pd.notna(rec.get("Year_clean")) else None,
            "Rating": round(rt_val, 2) if rt_val is not None else "N/A",
        })
        rank += 1
        if rank > top_n:
            break
    return pd.DataFrame(rows)

def apply_author_cap(isbn_list, top_n=10, max_per_author=None):
    # Filter to valid catalog ISBNs first so unknown rows never take up Top-N slots
    valid_list = [str(b).strip() for b in isbn_list if str(b).strip() in known_isbns]
    if not max_per_author or max_per_author <= 0:
        return valid_list[:top_n]
    counts, filtered = {}, []
    for isbn in valid_list:
        rec = book_idx.loc[isbn]
        if isinstance(rec, pd.DataFrame):
            rec = rec.iloc[0]
        author = str(rec.get("Book-Author", "")).strip().lower()
        if counts.get(author, 0) < max_per_author:
            filtered.append(isbn)
            counts[author] = counts.get(author, 0) + 1
        if len(filtered) == top_n:
            break
    return filtered

def get_author_of_isbn(isbn):
    if isbn not in book_idx.index:
        return ""
    rec = book_idx.loc[isbn]
    if isinstance(rec, pd.DataFrame):
        rec = rec.iloc[0]
    return str(rec.get("Book-Author", "")).strip().lower()

# Use the original cached demographic bucket search. It is a fallback lookup,
# not a new training procedure or a newly fitted demographic model.
def nearest_demo_bucket(country, age):
    c_clean = str(country).strip().lower() if country else ""
    buckets = [18, 25, 35, 45, 55, 65]
    if c_clean and age is not None:
        nearest_age = min(buckets, key=lambda b: abs(b - int(age)))
        if (c_clean, nearest_age) in data["demo_top50"]:
            return data["demo_top50"][(c_clean, nearest_age)]
    if c_clean:
        for b in buckets:
            if (c_clean, b) in data["demo_top50"]:
                return data["demo_top50"][(c_clean, b)]
    if age is not None:
        nearest_age = min(buckets, key=lambda b: abs(b - int(age)))
        for (_, b), recs in data["demo_top50"].items():
            if b == nearest_age:
                return recs
    return None

# Page 1: combine enabled user, book, demographic, rating and author signals.
# Track actual contributing signals separately so explanations do not change scores.
def combine_signals_recommender(
    user_id=None,
    selected_book_isbn=None,
    author_filter=None,
    country=None,
    age=None,
    use_rating=False,
    min_rating=7.0,
    top_n=10,
    max_per_author=None,
):
    """Combine any active toggles: User-ID, One Book, Author, Country, Age, and Rating-Based scoring."""
    scores = {}
    reasons = []
    provenance = {}  # UI-only explanation of actual contributing signals.

    def note(isbn, label):
        if label not in provenance.setdefault(isbn, []):
            provenance[isbn].append(label)
    seen = {str(b).strip() for b in data["seen_map"].get(user_id, [])} if user_id is not None and user_id in data["seen_map"] else set()
    if selected_book_isbn:
        seen.add(str(selected_book_isbn).strip())

    def add_ranked_list(isbn_seq, weight, label):
        if not isbn_seq:
            return
        added_any = False
        for idx, raw_isbn in enumerate(isbn_seq):
            isbn = str(raw_isbn).strip()
            if isbn in seen or isbn not in known_isbns:
                continue
            scores[isbn] = scores.get(isbn, 0.0) + weight * (1.0 / (idx + 1.0))
            note(isbn, label)
            added_any = True
        if added_any:
            reasons.append(label)

    # 1. User-ID signal (M8 Hybrid Ensemble)
    if user_id is not None and user_id in data["default_top50"]:
        add_ranked_list(data["default_top50"][user_id][:50], weight=2.0, label=f"User {user_id} (M8 Hybrid)")

    # 2. One Book signal (Related books via similarity + same author/era + title keywords)
    if selected_book_isbn and selected_book_isbn in book_idx.index:
        src = book_idx.loc[selected_book_isbn]
        if isinstance(src, pd.DataFrame):
            src = src.iloc[0]
        src_title = str(src.get("Book-Title", "Selected Book"))
        src_author = str(src.get("Book-Author", "")).strip().lower()
        src_year = src.get("Year_clean")

        book_cands = [str(b).strip() for b in data["live_sim"].get(selected_book_isbn, []) if str(b).strip() in known_isbns]

        # Same author books (excluding identical title duplicates if other titles exist)
        if src_author:
            same_auth_df = book_df[
                (book_df["Book-Author"].str.lower() == src_author)
                & (~book_df["ISBN"].isin(seen))
            ]
            # Prioritize different titles by the same author first, then alternate editions
            diff_title = same_auth_df[same_auth_df["Book-Title"].str.lower() != src_title.lower()]["ISBN"].head(30).tolist()
            same_title = same_auth_df[same_auth_df["Book-Title"].str.lower() == src_title.lower()]["ISBN"].head(10).tolist()
            for b in diff_title + same_title:
                if b not in book_cands:
                    book_cands.append(b)

        # Title keyword overlap (helps series/franchise matches like Harry Potter)
        title_words = [w for w in src_title.lower().split() if len(w) >= 4 and w.isalpha()]
        if title_words:
            kw_pattern = "|".join(title_words[:3])
            kw_matches = book_df[
                (~book_df["ISBN"].isin(seen))
                & (book_df["Book-Title"].str.lower().str.contains(kw_pattern, regex=True, na=False))
            ]["ISBN"].head(30).tolist()
            for b in kw_matches:
                if b not in book_cands:
                    book_cands.append(b)

        # Same publication era fallback
        if pd.notna(src_year):
            era_isbns = book_df[
                (~book_df["ISBN"].isin(seen))
                & (book_df["Year_clean"].between(float(src_year) - 3, float(src_year) + 3))
            ]["ISBN"].head(40).tolist()
            for b in era_isbns:
                if b not in book_cands:
                    book_cands.append(b)

        add_ranked_list(book_cands[:60], weight=1.8, label=f"Related to '{src_title[:28]}'")

    # 3. Country / Age demographic signal (M2)
    demo_list = nearest_demo_bucket(country, age)
    if demo_list:
        demo_desc = []
        if country:
            demo_desc.append(f"Country={country}")
        if age is not None:
            demo_desc.append(f"Age={age}")
        add_ranked_list(demo_list[:50], weight=1.2, label=f"M2 ({', '.join(demo_desc)})")

    # 4. Rating-based signal
    if use_rating:
        reasons.append(f"Rating-Based (min>={min_rating})")
        rated_candidates = []
        for isbn, cnt in isbn_rating_counts.items():
            if isbn in seen or isbn not in known_isbns or cnt < 1:
                continue
            avg_r = isbn_rating_sums[isbn] / cnt
            if avg_r >= min_rating:
                rated_candidates.append((isbn, avg_r + 0.1 * np.log1p(cnt)))
        rated_candidates.sort(key=lambda x: x[1], reverse=True)
        top_rated_isbns = [b for b, _ in rated_candidates[:50]]
        if top_rated_isbns:
            add_ranked_list(top_rated_isbns, weight=1.6, label="Top Rated")

    # 5. Author preference / filter boost
    auth_clean = str(author_filter).strip().lower() if author_filter else ""
    if auth_clean:
        reasons.append(f"Author='{author_filter}'")
        matching_author_isbns = book_df[
            (book_df["Book-Author"].str.lower().str.contains(auth_clean, na=False, regex=False))
            & (~book_df["ISBN"].isin(seen))
        ]["ISBN"].head(60).tolist()

        for isbn in matching_author_isbns:
            scores[isbn] = scores.get(isbn, 0.2) + 2.5
            note(isbn, "Author preference match")

        for cand_isbn in list(scores.keys()):
            if auth_clean in get_author_of_isbn(cand_isbn):
                scores[cand_isbn] += 1.5
                note(cand_isbn, "Author preference boost")

    # 6. Global popularity fallback (M1) when no active signal produced candidates
    if not scores:
        add_ranked_list(data["global_top50"][:50], weight=1.0, label="Tier 3: M1 Bayesian Popularity")

    if use_rating:
        for cand_isbn in list(scores.keys()):
            rt = get_book_rating_score(cand_isbn)
            if rt is not None:
                scores[cand_isbn] += max(0.0, (rt - 5.0) * 0.25)
                if rt > 5.0:
                    note(cand_isbn, "Rating score boost")

    ranked_isbns = [k for k, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]
    final_isbns = apply_author_cap(ranked_isbns, top_n=top_n, max_per_author=max_per_author)
    route_summary = " + ".join(reasons) if reasons else "Tier 3: M1 Bayesian Popularity"
    result = format_recs_df(final_isbns, top_n=top_n)
    result.attrs["signal_reasons"] = provenance
    return result, route_summary

# Page 2: serve the selected cached model/architecture. The default uses
# M8 when a known user's list is available, then M2, then global M1.
def run_lab_recommender(
    selection_mode="default",
    arch_key="opt1",
    model_key="M8",
    user_id=None,
    country=None,
    age=None,
    top_n=10,
    max_per_author=None,
    shortlist_k=300,
):
    seen = {str(b).strip() for b in data["seen_map"].get(user_id, [])} if user_id in data["seen_map"] else set()

    def default_cascade():
        if user_id is not None and user_id in data["default_top50"]:
            return [b for b in data["default_top50"][user_id] if str(b).strip() not in seen], "Tier 1: M8 (Hybrid Ensemble)"
        demo_recs = nearest_demo_bucket(country, age)
        if demo_recs:
            return [b for b in demo_recs if str(b).strip() not in seen], "Tier 2: M2 (Demographic Popularity)"
        return [b for b in data["global_top50"] if str(b).strip() not in seen], "Tier 3: M1 (Bayesian Popularity)"

    if selection_mode == "default":
        raw, route_msg = default_cascade()
    elif selection_mode == "architecture":
        if arch_key == "opt1":
            raw, tier = default_cascade()
            route_msg = f"{ARCH_LABELS['opt1']} -> {tier}"
        elif arch_key == "opt2":
            if user_id in data["by_model_top50"]["M8"]:
                m4_pool = set(data["by_model_top50"]["M4"].get(user_id, [])[:shortlist_k])
                m5_pool = set(data["by_model_top50"]["M5"].get(user_id, [])[:shortlist_k])
                shortlist = m4_pool | m5_pool
                m8_list = data["by_model_top50"]["M8"][user_id]
                filtered = [b for b in m8_list if b in shortlist and str(b).strip() not in seen]
                raw = filtered if filtered else [b for b in m8_list if str(b).strip() not in seen]
                route_msg = f"{ARCH_LABELS['opt2']} (Shortlist K={shortlist_k})"
            else:
                raw, tier = default_cascade()
                route_msg = f"{ARCH_LABELS['opt2']} -> Fallback {tier}"
        elif arch_key == "opt3":
            if user_id in data["by_model_top50"].get(model_key, {}):
                raw = [b for b in data["by_model_top50"][model_key][user_id] if str(b).strip() not in seen]
                route_msg = f"{ARCH_LABELS['opt3']} -> {MODEL_LABELS[model_key]}"
            else:
                raw, tier = default_cascade()
                route_msg = f"{ARCH_LABELS['opt3']} -> Cold-Start {tier}"
        elif arch_key == "opt4":
            effective_cap = max_per_author if max_per_author else 2
            raw, tier = default_cascade()
            final = apply_author_cap(raw, top_n=top_n, max_per_author=effective_cap)
            return format_recs_df(final, top_n=top_n), f"{ARCH_LABELS['opt4']} (Max/Author={effective_cap}) -> {tier}"
        else:
            raw, tier = default_cascade()
            route_msg = f"{ARCH_LABELS['opt5']} (Cached Lookup Active) -> {tier}"
    else:
        if model_key == "M1":
            raw = [b for b in data["global_top50"] if str(b).strip() not in seen]
            route_msg = f"Model Switcher -> {MODEL_LABELS['M1']}"
        elif model_key == "M2" and nearest_demo_bucket(country, age):
            raw = [b for b in nearest_demo_bucket(country, age) if str(b).strip() not in seen]
            route_msg = f"Model Switcher -> {MODEL_LABELS['M2']}"
        elif user_id in data["by_model_top50"].get(model_key, {}):
            raw = [b for b in data["by_model_top50"][model_key][user_id] if str(b).strip() not in seen]
            route_msg = f"Model Switcher -> {MODEL_LABELS[model_key]}"
        else:
            raw, tier = default_cascade()
            route_msg = f"Model Switcher ({model_key}) -> Cold-Start {tier}"

    final_isbns = apply_author_cap(raw, top_n=top_n, max_per_author=max_per_author)
    return format_recs_df(final_isbns, top_n=top_n), route_msg


# --- 3. Presentation: model and architecture reference (no training/score changes) ---
# These dictionaries are educational descriptions, not executable model training.
# Benchmark plots are calculated from the supplied CSV; unavailable measurements
# are not filled in or fabricated.
FAMILIES = {
    1: ("Popularity", "#e9b45e", "Uses overall or demographic popularity. Useful for serving recommendations without a personal interaction history."),
    2: ("Content-based", "#45d9c0", "Uses book metadata such as titles, authors and publication era. Can recommend books without co-rating evidence."),
    3: ("Memory-based collaborative", "#74a8ff", "Uses relationships in the user–book interaction matrix. Sparse interactions can reduce reliable neighbourhoods."),
    4: ("Latent factor & hybrid", "#b7a4ff", "Uses latent factors or combines recommendation signals. Blends complementary ranking evidence."),
    5: ("Neural & dense embedding", "#f398b9", "Uses learned nonlinear interactions or dense metadata representations. Quality depends on training data and configuration."),
}
# Algorithm-level explanations. Exact learned parameters are not available in app.py.
MODEL_INFO = {
    "M1": (1,"Bayesian Popularity","Aggregates book popularity and rating quality with a Bayesian adjustment, reducing overconfidence in books with few ratings.","Ratings and engagement","Book interaction statistics|Bayesian adjustment|Global ranking|Top-N list","Simple; works for anonymous users","Popularity bias; no personalized taste","Global fallback when no demographic or reader list is available."),
    "M2": (1,"Demographic Popularity","Retrieves popular books within country and age buckets, then falls back to available demographic groups.","Country, age and precomputed demographic rankings","Country / age|Demographic bucket|Cached book ranking|Top-N list","Useful without personal reading history","Coarse groups; demographic matching may be imperfect","Intermediate cold-start tier; not chosen on ranking performance alone."),
    "M3": (2,"TF-IDF Metadata","Represents book metadata as weighted sparse text features and retrieves similar items.","Book metadata text","Metadata text|TF-IDF vectors|Similarity search|Ranked books","Interpretable text similarity; broad reach","Weak semantic understanding; limited by metadata","Content baseline; compare its catalog reach with M8 using the benchmark below."),
    "M4": (2,"Author & Era Boosted","Content-based ranking that emphasizes author and publication-era relationships.","Author, publication year and metadata","Book metadata|Content candidates|Author / era boost|Ranked books","Strong metadata matches; useful for known preferences","May concentrate within authors or eras","Main 45% content component of the documented M8 blend."),
    "M5": (3,"Item-KNN","Uses neighbours of books in the interaction space to retrieve items associated with prior reader interactions.","User–book interactions","Interaction matrix|Item similarity|Nearest books|Ranked books","Personalized item relationships","Interaction sparsity and item cold start","35% collaborative component of the documented M8 blend."),
    "M6": (3,"User-KNN","Finds similar users based on book interaction patterns and recommends books associated with their neighbours.","User–book interactions","Interaction matrix|User similarity|Neighbour preferences|Ranked books","Intuitive peer-based recommendations","Sparse user history; costly neighbourhood search","Alternative collaborative baseline for comparison."),
    "M7": (4,"TruncatedSVD","Approximates a sparse interaction matrix using lower-dimensional latent factors to estimate relevance.","User–book interaction matrix","Sparse matrix|Truncated decomposition|Latent factors|Ranked books","Compact representations; captures latent patterns","Cold start; approximation and data sparsity","Latent-factor baseline against the ensemble."),
    "M8": (4,"Hybrid Ensemble","Combines author/era content, item-KNN, Bayesian quality and log engagement in a weighted ensemble.","Content, item relationships, ratings and engagement","Content + item-KNN|Quality + engagement|Weighted blend|Cached top-50","Combines complementary signals; strong comparative rank quality","Depends on candidate pools and weights; cold start requires fallback","Primary personalized engine selected for the default cascade."),
    "M9": (5,"Neural Collaborative Filtering (MLP)","Uses a multilayer perceptron to learn nonlinear user–item interaction scores.","User and item identifiers / embeddings","User + item inputs|Learned embeddings|MLP scoring|Ranked books","Flexible nonlinear interactions","Data hungry; sparse interactions can hurt generalization","Neural collaborative baseline; results are served from saved lists."),
    "M10": (5,"Dense Metadata Embeddings","Represents metadata using dense feature vectors for semantic or learned similarity ranking.","Book metadata","Metadata|Dense vectors|Similarity ranking|Top-N books","Compact representations; useful metadata-based signal","Depends on embedding method and metadata quality","Dense content baseline; exact embedding configuration not supplied."),
}
ARCH_INFO = {
    "opt1": ("Three-tier cascade", "Use the cached M8 user list when available; otherwise try the demographic M2 list, then the global M1 list.","Reader request|M8 if cached|Else M2 if demographic list|Else M1|Author cap / top-N","Simple serving and graceful fallback","Fallback is selected by list availability, not after final filtering; an exhausted list can return fewer books."),
    "opt2": ("Two-stage retrieval + reranking","Collect M4 and M5 candidate lists, intersect that union with the ordered M8 list, and use M8 order. If the intersection is empty, use the M8 list.","M4 + M5 cached lists|Candidate union|Intersect with M8|M8 order|Top-N","Combines targeted retrieval and existing hybrid ranking","This is cached-list filtering, not independent live reranking; Top-50 artifacts limit shortlist depth."),
    "opt3": ("Interactive model switcher","Serve the selected model's cached list for the target reader. If unavailable, use the default cascade.","Choose one of M1–M10|Cached user list|Default cascade if absent|Top-N","Compare algorithms for the same user","Model outputs depend on available saved lists."),
    "opt4": ("Diversity & coverage boosted","Run the default cascade and limit the number of books per author, with a default cap of two.","Default cascade|Author limit|Valid ISBNs|Top-N","Controls concentration by author","Author cap can leave fewer results; no new diversity model is trained."),
    "opt5": ("Offline lookup + cold-start","The current implementation calls the same default cascade using cached lookups; the interface labels it as live cold-start scoring.","Cached reader lookup|Demographic fallback|Global fallback|Top-N","Low serving overhead from cached lists","The supplied code does not implement a separate online scoring model."),
}
METRICS = {
    "Precision@10": ("Precision@10", "Fraction of the ten recommended items that are relevant."),
    "Recall@10": ("Recall@10", "Fraction of relevant items recovered in the top ten."),
    "NDCG@10": ("NDCG@10", "Ranking quality that rewards relevant items closer to the top."),
    "HitRate@10": ("Hit rate@10", "Fraction of evaluated users with at least one relevant hit."),
    "Catalog_Coverage": ("Catalog coverage", "Fraction of the evaluation catalog reached by recommendations."),
}
METRIC_KEYS = list(METRICS)

def esc(value):
    return html.escape(str(value), quote=True)

def hero(title, description, section):
    st.markdown(f'<div class="hero"><div class="hero-eyebrow">{esc(section)}</div><h1>{esc(title)}</h1><p>{esc(description)}</p></div>', unsafe_allow_html=True)

def route_box(route, elapsed_ms=None):
    duration = f" · Serving time: {elapsed_ms:,.1f} ms" if elapsed_ms is not None else ""
    st.markdown(f'<div class="route"><small>Actual request route{esc(duration)}</small><br>{esc(route)}</div>', unsafe_allow_html=True)

def flow(sequence):
    nodes = sequence.split("|") if isinstance(sequence, str) else sequence
    st.markdown('<div class="flow">' + '<div class="flow-arrow">→</div>'.join(f'<div class="flow-step">{esc(n)}</div>' for n in nodes) + '</div>', unsafe_allow_html=True)

# Normalize CSV model names (M1/M2 lack some family prefixes), parse the actual
# reported metrics and preserve each available model's family association.
def parse_benchmark(raw):
    """Parse stable model IDs, including M1/M2 rows without a family prefix."""
    if raw is None or "Model" not in raw:
        return pd.DataFrame(columns=["Model_ID","Name","Family",*METRIC_KEYS])
    frame = raw.copy()
    frame["Model_ID"] = frame["Model"].astype(str).str.extract(r"\b(M(?:10|[1-9]))\s*:", expand=False)
    frame = frame[frame["Model_ID"].isin(MODEL_INFO)].copy()
    frame["Name"] = frame["Model_ID"].map(lambda x: MODEL_INFO[x][1])
    frame["Family"] = frame["Model_ID"].map(lambda x: MODEL_INFO[x][0])
    for key in METRIC_KEYS:
        frame[key] = pd.to_numeric(frame[key], errors="coerce") if key in frame else np.nan
        frame.loc[~frame[key].between(0,1),key] = np.nan
    return frame.drop_duplicates(subset="Model_ID", keep="first")

benchmark = parse_benchmark(data["bench_df"])

def plot_layout(fig, height=390):
    fig.update_layout(template="plotly_dark", paper_bgcolor="#142238", plot_bgcolor="#142238",
                      font=dict(color="#e5effb",family="Arial"), height=height,
                      margin=dict(l=14,r=25,t=34,b=14), legend=dict(orientation="h",y=-.18),
                      coloraxis_colorbar=dict(tickformat=".0%"))
    fig.update_xaxes(gridcolor="#2b4059")
    fig.update_yaxes(gridcolor="#2b4059")
    return fig

def metric_bar(frame, key, chart_key):
    valid = frame.dropna(subset=[key]).sort_values(key)
    if valid.empty:
        st.info(f"No {METRICS[key][0]} values available.")
        return
    if px is None:
        st.bar_chart(valid.set_index("Model_ID")[key] * 100)
        st.caption(f"{METRICS[key][0]} (%)")
        return
    fig = go.Figure(go.Bar(
        x=valid[key],y=valid["Model_ID"],orientation="h",
        marker_color=["#45d9c0" if m=="M8" else FAMILIES[int(f)][1] for m,f in zip(valid["Model_ID"],valid["Family"])],
        text=[f"{v:.2%}" for v in valid[key]],textposition="outside",cliponaxis=False,
        customdata=valid["Name"],hovertemplate="%{y} · %{customdata}<br>%{x:.2%}<extra></extra>",
    ))
    fig.update_xaxes(tickformat=".0%",range=[0,max(valid[key].max()*1.22,.01)],title=METRICS[key][0])
    st.plotly_chart(plot_layout(fig,max(225,38*len(valid)+85)),use_container_width=True,key=chart_key)

def metric_cards(model_id):
    row=benchmark[benchmark["Model_ID"]==model_id]
    if row.empty:
        st.info("No benchmark row is available for this model.")
        return
    cols=st.columns(5)
    for col,key in zip(cols,METRIC_KEYS):
        val=row.iloc[0][key]
        rank=int((benchmark[key]>val).sum()+1) if pd.notna(val) else None
        col.metric(METRICS[key][0],f"{val:.2%}" if pd.notna(val) else "N/A",
                   delta=f"Rank {rank}/{benchmark[key].notna().sum()}" if rank else None,delta_color="off")

def weight_chart(key):
    names=["Author & era (M4)","Item-KNN (M5)","Bayesian quality","Log engagement"]
    weights=[.45,.35,.12,.08]  # Documented in the supplied app.py, not estimated feature importance.
    if go is not None:
        fig=go.Figure(go.Pie(labels=names,values=weights,hole=.62,
                             marker=dict(colors=["#45d9c0","#74a8ff","#e9b45e","#b7a4ff"]),
                             textinfo="label+percent",textposition="inside",
                             hovertemplate="%{label}: %{percent}<extra></extra>"))
        fig.update_layout(showlegend=False)
        st.plotly_chart(plot_layout(fig,330),use_container_width=True,key=key)
    else:
        st.bar_chart(pd.DataFrame({"Weight (%)":np.array(weights)*100},index=names))
    st.caption("Documented ensemble weights from the original app, not measured per-book contributions.")

def model_profile(model_id, prefix):
    family,name,description,inputs,steps,advantages,limits,role=MODEL_INFO[model_id]
    st.subheader(f"{model_id} · {name}")
    st.caption(f"Family {family} — {FAMILIES[family][0]}")
    st.write(description)
    flow(steps)
    st.markdown(f"**Inputs:** {inputs}")
    a,b=st.columns(2)
    a.markdown(f"**Strengths**\n\n{advantages}")
    b.markdown(f"**Limitations**\n\n{limits}")
    st.markdown(f"**Project role:** {role}")
    metric_cards(model_id)
    st.caption("Offline model results come from benchmark_10_models.csv. Training hyperparameters and exact implementation details are not supplied in app.py.")
    if model_id=="M8":
        weight_chart(prefix+"_weights")

def architecture_profile(arch):
    name,desc,steps,benefit,limit=ARCH_INFO[arch]
    st.subheader(name)
    st.write(desc)
    flow(steps)
    st.markdown(f"**Benefits:** {benefit}")
    st.markdown(f"**Current implementation limitations:** {limit}")
    st.caption("Architecture-level evaluation results are not present in the supplied benchmark CSV. Model metrics are not architecture metrics.")

# Compare M8 against alternatives using the actual K=10 benchmark. The M2/M1
# fallback rationale is availability, not superior accuracy.
def default_insights(prefix):
    st.subheader("Why M8 is the default personalized engine")
    metric_cards("M8")
    wins=[]
    for key in METRIC_KEYS:
        row=benchmark[benchmark.Model_ID=="M8"]
        if not row.empty and pd.notna(row.iloc[0][key]) and row.iloc[0][key]==benchmark[key].max():
            wins.append(METRICS[key][0])
    if wins:
        st.success("M8 leads (or ties for the lead) on: "+", ".join(wins)+".")
    else:
        st.info("Selection evidence requires the benchmark CSV.")
    st.write("The ensemble blends content similarity, item relationships, rating quality and engagement. It is the project's configured primary model, not a guarantee of high absolute recommendation accuracy.")
    a,b=st.columns([1,1.25])
    with a:
        st.markdown("**Ensemble composition**")
        weight_chart(prefix+"_default_weights")
    with b:
        st.markdown("**Default engine vs. other models**")
        if not benchmark.empty:
            metric_bar(benchmark,"HitRate@10",prefix+"_default_bar")
        else:
            st.info("Benchmark metrics unavailable.")
    st.markdown("**Why M8 → M2 → M1?**")
    flow(["Known reader: M8","Else demographic list: M2","Else global list: M1"])
    st.write("M2 provides demographic fallback; M1 provides a global fallback. They are chosen for availability without user history, not for superior offline ranking performance. No separate cold-start or cascade evaluation is supplied.")
    with st.expander("Cascade limitations"):
        st.write(ARCH_INFO["opt1"][4])

# --- 4. Book cards and result presentation ---
# Display-only operations: cover lookup, rating labels, safe HTML gallery,
# sorting, CSV export and details. Sorting does not change original model rank.
@st.cache_data
def extra_cover_urls(path, modified):
    # Optional display-only metadata from original dataset. Preserve ISBN strings.
    frame=pd.read_csv(path,sep=";",encoding="latin-1",on_bad_lines="skip",
                      dtype={"ISBN":str},usecols=lambda c:c in {"ISBN","Image-URL-M","Image-URL-L","Image-URL-S"})
    if "ISBN" not in frame:
        return {}
    frame["ISBN"]=frame.ISBN.str.strip()
    return frame.drop_duplicates("ISBN").set_index("ISBN").to_dict("index")

def cover_metadata():
    for p in (Path(ARTIFACT_DIR,"Books.csv"),Path(ARTIFACT_DIR).parent/"Books.csv"):
        if p.is_file():
            try:
                return extra_cover_urls(str(p),p.stat().st_mtime_ns)
            except Exception:
                return {}
    return {}

def safe_cover_url(value):
    if not isinstance(value,str):
        return None
    value=value.strip()
    try:
        parsed=urlparse(value)
        if parsed.scheme.lower() not in {"http","https"} or not parsed.netloc or parsed.username or parsed.password:
            return None
    except ValueError:
        return None
    # CSS strings and HTML attributes must not be injectable.
    if re.search(r'[\x00-\x20"\'()<>\\]',value):
        return None
    return value

def book_cover(isbn, extra):
    rec=book_idx.loc[isbn] if isbn in book_idx.index else {}
    if isinstance(rec,pd.DataFrame):
        rec=rec.iloc[0]
    for source in (rec,extra.get(isbn,{})):
        for col in ("Image-URL-L","Image-URL-M","Image-URL-S","image_url","cover_url"):
            url=safe_cover_url(source.get(col))
            if url:
                return url
    if re.fullmatch(r"[0-9]{9}[0-9Xx]|[0-9]{13}",isbn):
        return f"https://covers.openlibrary.org/b/isbn/{isbn}-M.jpg?default=false"
    return None

def rating_label(isbn,value):
    try:
        number=float(value)
        if not np.isfinite(number):
            return "Rating unavailable"
    except (ValueError,TypeError):
        return "Rating unavailable"
    source="Liked-book mean"
    if RATING_COL and isbn in book_idx.index:
        rec=book_idx.loc[isbn]
        if isinstance(rec,pd.DataFrame):
            rec=rec.iloc[0]
        if pd.notna(rec.get(RATING_COL)):
            source={"avg_rating":"Avg rating","mean_rating":"Mean rating","bayesian_score":"Bayesian score",
                    "Book-Rating":"Book rating","rating":"Rating"}.get(RATING_COL,RATING_COL)
    return f"★ {number:.2f} · {source}"

# One shared renderer keeps the two recommendation pages visually consistent.
# Unique widget keys allow gallery/table controls to keep their own state.
def present_results(frame, prefix, route=None, elapsed=None, history=False):
    st.subheader("Previously liked books" if history else "Recommended books")
    if route:
        route_box(route,elapsed)
    if frame is None or frame.empty:
        st.warning("No books are available for this request. Try different inputs or relax the author cap.")
        return
    provenance=frame.attrs.get("signal_reasons",{})
    left,right,action=st.columns([1,1.2,1])
    view=left.radio("Display",["Book gallery","Table"],horizontal=True,key=prefix+"_view")
    sort=right.selectbox("Sort results",["Recommendation order","Rating: high to low","Year: newest","Title: A–Z"],key=prefix+"_sort")
    shown=frame.copy()
    if sort=="Rating: high to low":
        shown=shown.assign(_sort=pd.to_numeric(shown["Rating"],errors="coerce")).sort_values("_sort",ascending=False,na_position="last",kind="stable").drop(columns="_sort")
    elif sort=="Year: newest":
        shown=shown.assign(_sort=pd.to_numeric(shown["Year"],errors="coerce")).sort_values("_sort",ascending=False,na_position="last",kind="stable").drop(columns="_sort")
    elif sort=="Title: A–Z":
        shown=shown.sort_values("Book-Title",key=lambda s:s.str.casefold(),kind="stable")
    action.download_button("Export CSV",shown.to_csv(index=False).encode("utf-8"),file_name="liked_books.csv" if history else "recommendations.csv",mime="text/csv",key=prefix+"_download",use_container_width=True)
    st.caption(f"{len(shown)} books displayed · Original model ranks retained when sorting.")
    def explain(isbn):
        if history: return "Saved liked-book history"
        if isbn in provenance: return " · ".join(provenance[isbn])
        return "Returned by the displayed request route."
    if view=="Table":
        table=shown.copy()
        table["Rating source / value"]=[rating_label(str(r.ISBN),r.Rating) for r in shown.itertuples(index=False)]
        table["Recommendation evidence"]=[explain(str(i)) for i in shown.ISBN]
        st.dataframe(table,use_container_width=True,hide_index=True)
    else:
        extra=cover_metadata()
        cards=[]
        for _,r in shown.iterrows():
            isbn=str(r["ISBN"])
            url=book_cover(isbn,extra)
            title=r["Book-Title"]
            cover=f'<div class="cover-image" style="background-image:url(&quot;{esc(url)}&quot;)"></div>' if url else ""
            year=str(int(r["Year"])) if pd.notna(r["Year"]) else "Year unavailable"
            cards.append(f'<article class="book-card"><div class="book-cover"><div class="cover-placeholder">{esc(str(title)[:70])}</div>{cover}<div class="book-rank">#{esc(r["Rank"])}</div></div><div class="book-info"><div class="book-title">{esc(title)}</div><div class="book-author">{esc(r["Book-Author"])}</div><div class="book-meta">{esc(year)} · ISBN {esc(isbn)}</div><div class="rating">{esc(rating_label(isbn,r["Rating"]))}</div><div class="book-reason">{esc(explain(isbn))}</div></div></article>')
        st.markdown('<div class="book-grid">' + ''.join(cards) + '</div>',unsafe_allow_html=True)
        st.caption("Covers use saved catalog URLs or an ISBN-based Open Library lookup. A title placeholder remains if a cover cannot load.")
    with st.expander("Book details",expanded=False):
        label_map={str(r["Rank"]):f'#{r["Rank"]} · {r["Book-Title"]}' for _,r in shown.iterrows()}
        selected=st.selectbox("Choose a result",list(label_map),format_func=label_map.get,key=prefix+"_detail")
        detail=shown[shown["Rank"].astype(str)==selected].iloc[0]
        st.write(detail["Book-Title"])
        st.write(f'Author: {detail["Book-Author"]} · ISBN: {detail["ISBN"]}')
        st.write(rating_label(str(detail["ISBN"]),detail["Rating"]))
        st.write(explain(str(detail["ISBN"])))
    st.caption("Rating values are existing artifact values or the original liked-book mean fallback; Bayesian scores are labeled separately. These are not predicted relevance scores.")

# --- 5. Navigation and the existing six-toggle recommendation page ---
st.sidebar.title("📚 Book discovery")
pages=["1. Recommendations (Combined Toggles)","2. Model & Architecture Lab (10 Models + 5 Options)","3. Benchmark & Family Insights"]
active_page=st.sidebar.radio("Workspace",pages,index=0 if ARTIFACTS_READY else 2,
                             format_func=lambda p:["Discover books","Model & architecture lab","Benchmark & family insights"][pages.index(p)])
st.sidebar.markdown("---")
st.sidebar.caption("10 models · 5 families · 5 architectures")
# Tell the user which background was actually loaded; missing files never
# prevent recommendation or benchmark functionality from running.
if BACKGROUND_LOADED:
    st.sidebar.caption(f"Background: {BACKGROUND_LOADED}")
else:
    st.sidebar.warning(f"Background not found. Keep {BACKGROUND_FILENAME} beside app.py.")
if ARTIFACTS_READY:
    st.sidebar.success("Recommendation artifacts loaded")
else:
    st.sidebar.warning("Benchmark-only mode")
    with st.sidebar.expander("Artifact availability"):
        if missing_artifacts:
            st.write("Missing:",missing_artifacts)
        if artifact_error:
            st.write(artifact_error)
    if active_page != pages[2]:
        st.warning("To run recommendations, place this app beside the seven original pickle files. Benchmark & Family Insights is available without them.")
        st.stop()

available_uids=sorted(list(data["default_top50"].keys()))
author_options=data["all_authors"]
book_dropdown_map=data["all_book_options"]
available_countries=sorted(list({c for c,_ in data["demo_top50"].keys() if c}))

# PAGE 1: DISCOVER BOOKS — all six recommendation toggles remain available.
if active_page==pages[0]:
    hero("Find your next great read","Discover personalized books by combining your reader history, demographics, favorite authors, a related book and rating signals.","Book recommendation workbench")
    st.subheader("Personalize your recommendations")
    st.caption("Enable any combination of the six original signals. Rating minimum contributes to ranking; it is not a strict final-result filter.")
    c1, c2, c3 = st.columns(3)
    c4, c5, c6 = st.columns(3)

    with c1:
        use_uid = st.toggle("Use User-ID", value=False)
        picked_uid = st.selectbox(
            "User-ID",
            options=available_uids,
            index=0 if available_uids else None,
            disabled=not use_uid,
            format_func=lambda u: f"User {u} ({len(data['liked_map'].get(u, []))} liked)",
        )

    with c2:
        use_age = st.toggle("Use Age", value=False)
        picked_age = st.number_input("Age", min_value=10, max_value=100, value=28, step=1, disabled=not use_age)

    with c3:
        use_country = st.toggle("Use Country", value=False)
        country_opts = available_countries if available_countries else ["usa", "canada", "united kingdom", "germany", "australia", "india"]
        picked_country = st.selectbox("Country", options=country_opts, index=0, disabled=not use_country)

    with c4:
        use_author = st.toggle("Use Author", value=False)
        if not use_author:
            st.selectbox(
                "Author (type to filter)",
                options=["Toggle ON 'Use Author' to pick an author"],
                disabled=True,
            )
            picked_author = None
        else:
            picked_author = st.selectbox(
                f"Author ({len(author_options):,} available — click & type)",
                options=author_options,
                index=0,
            )

    with c5:
        use_one_book = st.toggle("Use One Book (Related Books)", value=False)
        if not use_one_book:
            st.selectbox(
                "Select One Book (type to filter)",
                options=["Toggle ON 'Use One Book' to pick a book"],
                disabled=True,
            )
            picked_book_isbn = None
        else:
            chosen_book_lbl = st.selectbox(
                f"Select One Book ({len(book_dropdown_map):,} available — click & type)",
                options=list(book_dropdown_map.keys()),
                index=0,
            )
            picked_book_isbn = book_dropdown_map.get(chosen_book_lbl)

    with c6:
        use_rating = st.toggle("Rating-Based Mode", value=False)
        min_rating = st.slider(
            "Minimum Avg Rating",
            min_value=1.0,
            max_value=10.0,
            value=7.0,
            step=0.5,
            disabled=not use_rating,
        )
        top_n_p1 = st.slider("Top-N Books", min_value=5, max_value=20, value=10, key="p1_topn")
        cap_p1 = st.number_input("Max per Author (0 = off)", min_value=0, max_value=10, value=0, key="p1_cap")

    started = time.perf_counter()
    recs_df, active_signals = combine_signals_recommender(
        user_id=picked_uid if use_uid else None,
        selected_book_isbn=picked_book_isbn if use_one_book else None,
        author_filter=picked_author if use_author and picked_author else None,
        country=picked_country if use_country else None,
        age=picked_age if use_age else None,
        use_rating=use_rating,
        min_rating=min_rating,
        top_n=top_n_p1,
        max_per_author=cap_p1 if cap_p1 > 0 else None,
    )

    elapsed=(time.perf_counter()-started)*1000
    present_results(recs_df,"discover",active_signals,elapsed)
    if use_uid and picked_uid in data["liked_map"]:
        with st.expander(f"Reading history · User {picked_uid}",expanded=False):
            hist_isbns=[isbn for isbn,_ in data["liked_map"][picked_uid][:10]]
            present_results(format_recs_df(hist_isbns,top_n=10),"history",history=True)

# PAGE 2: MODEL & ARCHITECTURE LAB — inspect and compare existing cached results.
elif active_page==pages[1]:
    hero("Model & architecture lab","Explore and compare the original ten recommenders, five serving strategies and the selected default cascade.","Experiment workspace")
    mode=st.radio("Control mode",["Default","Architecture","Model"],horizontal=True)
    selection_mode={"Default":"default","Architecture":"architecture","Model":"model_switcher"}[mode]
    sel_arch,sel_model="opt1","M8"
    controls=st.columns(2)
    if mode=="Architecture":
        sel_arch=controls[0].selectbox("Architecture",list(ARCH_LABELS),format_func=lambda k:ARCH_LABELS[k])
        if sel_arch=="opt3":
            sel_model=controls[1].selectbox("Model for this architecture",list(MODEL_LABELS),format_func=MODEL_LABELS.get)
    elif mode=="Model":
        family=controls[0].selectbox("Model family",list(FAMILIES),index=3,format_func=lambda f:f"Family {f} · {FAMILIES[f][0]}")
        options=[m for m in MODEL_LABELS if MODEL_INFO[m][0]==family]
        sel_model=controls[1].selectbox("Model",options,index=options.index("M8") if "M8" in options else 0,format_func=MODEL_LABELS.get)
    else:
        st.info("Default: M8 Hybrid Ensemble → M2 Demographic Popularity → M1 Bayesian Popularity")
    lab_uid=st.selectbox("Target reader",available_uids,index=0 if available_uids else None,key="lab_uid",
                         format_func=lambda u:f"User {u} ({len(data['liked_map'].get(u,[]))} liked books)")
    with st.expander("Advanced settings",expanded=False):
        c1,c2,c3=st.columns(3)
        lab_topn=c1.slider("Top-N",5,20,10,key="lab_topn")
        lab_cap=c2.number_input("Max books per author (0 = off)",0,10,0,key="lab_cap")
        lab_shortlist=c3.slider("Shortlist K (Option 2)",50,500,300,step=50,key="lab_shortlist")
        c1.caption("Top-50 artifact lists limit actual shortlist depth.")
        lab_country=c2.selectbox("Fallback country",["usa","canada","united kingdom","germany","australia","india"],key="lab_c")
        lab_age=c3.number_input("Fallback age",10,100,28,key="lab_age")
    run_args=dict(user_id=lab_uid,country=lab_country,age=lab_age,top_n=lab_topn,
                  max_per_author=lab_cap if lab_cap>0 else None,shortlist_k=lab_shortlist)
    started=time.perf_counter()
    lab_df,lab_route=run_lab_recommender(selection_mode=selection_mode,arch_key=sel_arch,model_key=sel_model,**run_args)
    elapsed=(time.perf_counter()-started)*1000
    present_results(lab_df,"lab",lab_route,elapsed)
    with st.expander("Compare a second model with the current results"):
        other=st.selectbox("Comparison model",list(MODEL_LABELS),format_func=MODEL_LABELS.get,key="comparison_model")
        other_start=time.perf_counter()
        other_df,other_route=run_lab_recommender(selection_mode="model_switcher",model_key=other,**run_args)
        other_elapsed=(time.perf_counter()-other_start)*1000
        c1,c2=st.columns(2)
        with c1:
            st.markdown("**Current configuration**")
            route_box(lab_route,elapsed)
            st.dataframe(lab_df,use_container_width=True,hide_index=True)
        with c2:
            st.markdown(f"**Comparison: {other}**")
            route_box(other_route,other_elapsed)
            st.dataframe(other_df,use_container_width=True,hide_index=True)
        if "ISBN" in lab_df and "ISBN" in other_df:
            st.caption(f"Common ISBNs: {len(set(lab_df.ISBN)&set(other_df.ISBN))}. This is a request-level comparison, not an offline accuracy benchmark.")
    st.divider()
    tabs=st.tabs(["Active configuration","All 10 models","All 5 architectures"])
    with tabs[0]:
        if mode=="Default":
            default_insights("lab")
        elif mode=="Architecture":
            architecture_profile(sel_arch)
        else:
            model_profile(sel_model,"lab_active")
    with tabs[1]:
        choice=st.selectbox("Explore model details",list(MODEL_LABELS),format_func=MODEL_LABELS.get,key="profile_model")
        model_profile(choice,"lab_profile")
    with tabs[2]:
        choice=st.selectbox("Explore architecture details",list(ARCH_LABELS),format_func=ARCH_LABELS.get,key="profile_arch")
        architecture_profile(choice)

# PAGE 3: BENCHMARK — display reported metrics, family comparisons and default justification.
else:
    hero("Benchmark & family insights","Compare measured ranking quality, catalog reach, model families and the evidence behind the default model selection.","Offline evaluation")
    if benchmark_error:
        st.error(f"Could not read benchmark CSV: {benchmark_error}")
    if benchmark.empty:
        st.warning("No valid model benchmark rows found. Place benchmark_10_models.csv beside app.py.")
    elif len(benchmark)!=10:
        st.warning(f"Found {len(benchmark)} unique valid model rows of 10 expected. Missing metrics are not estimated.")
    tabs=st.tabs(["Benchmark overview","Model families","Default model & cascade","Model & architecture reference"])
    with tabs[0]:
        st.subheader("Evaluation at K = 10")
        if not benchmark.empty:
            a,b,c=st.columns(3)
            a.metric("Models evaluated",len(benchmark))
            b.metric("Model families",benchmark.Family.nunique())
            c.metric("Reported metrics",sum(benchmark[k].notna().any() for k in METRIC_KEYS))
            f1,f2=st.columns(2)
            metric=f1.selectbox("Compare metric",METRIC_KEYS,format_func=lambda k:METRICS[k][0],key="benchmark_metric")
            fam=f2.selectbox("Filter family",[0,*FAMILIES],format_func=lambda f:"All families" if f==0 else f"F{f} · {FAMILIES[f][0]}",key="benchmark_family")
            selected=benchmark if fam==0 else benchmark[benchmark.Family==fam]
            st.caption(METRICS[metric][1]+" Higher is better.")
            available=selected.dropna(subset=[metric])
            if not available.empty:
                winner=available.loc[available[metric].idxmax()]
                st.success(f"Best in selection: {winner.Model_ID} · {winner.Name} — {winner[metric]:.2%}")
            metric_bar(selected,metric,"benchmark_selected")
            st.subheader("Metric comparison heatmap")
            heat=benchmark.sort_values("Model_ID",key=lambda s:s.str[1:].astype(int)).set_index("Model_ID")[METRIC_KEYS]
            if go is not None:
                z=heat.to_numpy(dtype=float)
                fig=go.Figure(go.Heatmap(z=z,x=[METRICS[k][0] for k in METRIC_KEYS],y=heat.index,
                                         colorscale=[[0,"#15263d"],[.45,"#326d93"],[1,"#51d9b7"]],
                                         text=[[f"{v:.2%}" if np.isfinite(v) else "N/A" for v in row] for row in z],
                                         texttemplate="%{text}",hovertemplate="%{y} · %{x}: %{z:.2%}<extra></extra>",
                                         colorbar=dict(tickformat=".0%")))
                fig.update_yaxes(autorange="reversed")
                st.plotly_chart(plot_layout(fig,440),use_container_width=True,key="heatmap")
            else:
                st.dataframe(heat*100,use_container_width=True)
                st.caption("Heatmap values shown as percentages.")
            st.subheader("Ranking quality versus catalog reach")
            scatter=benchmark.dropna(subset=["NDCG@10","Catalog_Coverage"])
            if px is not None and not scatter.empty:
                fig=px.scatter(scatter,x="Catalog_Coverage",y="NDCG@10",color="Model_ID",text="Model_ID",
                               color_discrete_map={m:FAMILIES[info[0]][1] for m,info in MODEL_INFO.items()},
                               hover_name="Name",size_max=15)
                fig.update_traces(marker=dict(size=12),textposition="top center")
                fig.update_xaxes(tickformat=".0%",title="Catalog coverage")
                fig.update_yaxes(tickformat=".0%",title="NDCG@10")
                fig.update_layout(showlegend=False)
                st.plotly_chart(plot_layout(fig,390),use_container_width=True,key="scatter")
            elif not scatter.empty:
                st.scatter_chart(scatter,x="Catalog_Coverage",y="NDCG@10")
            st.subheader("All model results")
            table=benchmark[["Model_ID","Name","Family",*METRIC_KEYS]].copy().sort_values(metric,ascending=False)
            # Use percentage columns for readability. Raw benchmark download remains unchanged.
            for k in METRIC_KEYS: table[k]=table[k]*100
            table=table.rename(columns={k:METRICS[k][0]+" (%)" for k in METRIC_KEYS})
            numeric_columns=[METRICS[k][0]+" (%)" for k in METRIC_KEYS]
            # Pandas Styler optionally requires Jinja2. A missing package
            # must not crash the dashboard; the original table is still valid.
            try:
                styled = table.style.apply(
                    lambda col: ["background-color: #196550; color: #ffffff; font-weight: bold"
                                 if pd.notna(v) and v == col.max() else "" for v in col],
                    subset=numeric_columns,
                )
            except (AttributeError, ImportError, ModuleNotFoundError):
                styled = table
            st.dataframe(styled,use_container_width=True,hide_index=True,
                         column_config={METRICS[k][0]+" (%)":st.column_config.NumberColumn(format="%.2f") for k in METRIC_KEYS})
            if data["bench_df"] is not None:
                st.download_button("Download original benchmark CSV",benchmark_path.read_bytes(),file_name="benchmark_10_models.csv",mime="text/csv")
            with st.expander("Metric definitions and evaluation limitations"):
                for key,(title,definition) in METRICS.items():
                    st.markdown(f"**{title}:** {definition}")
                st.write("Only K=10 is present. Inference time, training time, cold-start subsets, evaluation cohort sizes and architecture-level measurements are not supplied. The timing displayed in the lab measures the current serving call only.")
    with tabs[1]:
        st.subheader("Five recommendation model families")
        if not benchmark.empty:
            fam_metric=st.selectbox("Family comparison metric",METRIC_KEYS,format_func=lambda k:METRICS[k][0],key="family_metric")
            means=benchmark.groupby("Family")[fam_metric].mean().dropna()
            if not means.empty:
                labels=[f"F{f} · {FAMILIES[int(f)][0]}" for f in means.index]
                if go is not None:
                    fig=go.Figure(go.Bar(x=means.values,y=labels,orientation="h",marker_color=[FAMILIES[int(f)][1] for f in means.index],
                                         text=[f"{v:.2%}" for v in means],textposition="outside",cliponaxis=False))
                    fig.update_xaxes(tickformat=".0%",range=[0,max(means.max()*1.25,.01)])
                    st.plotly_chart(plot_layout(fig,335),use_container_width=True,key="family_mean")
                else:
                    st.bar_chart(pd.DataFrame({METRICS[fam_metric][0]+" (%)":means.values*100},index=labels))
                st.caption("Simple mean of available model metric values within each family; not a separately evaluated family ensemble.")
        for family,(name,color,desc) in FAMILIES.items():
            with st.expander(f"F{family} · {name}",expanded=family==4):
                st.write(desc)
                ids=[m for m in MODEL_INFO if MODEL_INFO[m][0]==family]
                c1,c2=st.columns(2)
                for col,m in zip([c1,c2],ids):
                    with col:
                        st.markdown(f"**{m} · {MODEL_INFO[m][1]}**")
                        st.caption(MODEL_INFO[m][5])
                if not benchmark.empty:
                    metric_bar(benchmark[benchmark.Family==family],"NDCG@10",f"family_{family}_ndcg")
    with tabs[2]:
        default_insights("benchmark")
        if not benchmark.empty:
            row=benchmark[benchmark.Model_ID=="M8"]
            if not row.empty:
                st.subheader("M8 versus strongest alternative per metric")
                comparison=[]
                other=benchmark[benchmark.Model_ID!="M8"]
                for key in METRIC_KEYS:
                    valid=other.dropna(subset=[key])
                    if valid.empty or pd.isna(row.iloc[0][key]): continue
                    best=valid.loc[valid[key].idxmax()]
                    primary=row.iloc[0][key]
                    comparison.append({"Metric":METRICS[key][0],"M8":f"{primary:.2%}","Best alternative":f"{best.Model_ID} · {best[key]:.2%}",
                                       "Difference (percentage points)":round((primary-best[key])*100,2)})
                st.dataframe(pd.DataFrame(comparison),use_container_width=True,hide_index=True)
                st.caption("Negative differences identify metrics where an alternative outperforms the default.")
    with tabs[3]:
        st.subheader("Algorithm reference")
        ref_model=st.selectbox("Select model",list(MODEL_LABELS),format_func=MODEL_LABELS.get,key="benchmark_ref_model")
        model_profile(ref_model,"benchmark_ref")
        st.divider()
        st.subheader("Serving architecture reference")
        ref_arch=st.selectbox("Select architecture",list(ARCH_LABELS),format_func=ARCH_LABELS.get,key="benchmark_ref_arch")
        architecture_profile(ref_arch)

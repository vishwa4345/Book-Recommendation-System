import json
import os
import pickle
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

# --- 1. Cached Artifact Loaders ---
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
    bench_df = pd.read_csv(bench_path) if os.path.exists(bench_path) else None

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

required_file = os.path.join(ARTIFACT_DIR, "book_lookup.pkl")
if not os.path.exists(required_file):
    st.error(f"Artifacts not found in `{ARTIFACT_DIR}`. Ensure `app.py` is inside `book_rec_artifacts/`.")
    st.stop()

data = load_artifacts()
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

        for cand_isbn in list(scores.keys()):
            if auth_clean in get_author_of_isbn(cand_isbn):
                scores[cand_isbn] += 1.5

    # 6. Global popularity fallback (M1) when no active signal produced candidates
    if not scores:
        add_ranked_list(data["global_top50"][:50], weight=1.0, label="Tier 3: M1 Bayesian Popularity")

    if use_rating:
        for cand_isbn in list(scores.keys()):
            rt = get_book_rating_score(cand_isbn)
            if rt is not None:
                scores[cand_isbn] += max(0.0, (rt - 5.0) * 0.25)

    ranked_isbns = [k for k, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]
    final_isbns = apply_author_cap(ranked_isbns, top_n=top_n, max_per_author=max_per_author)
    route_summary = " + ".join(reasons) if reasons else "Tier 3: M1 Bayesian Popularity"
    return format_recs_df(final_isbns, top_n=top_n), route_summary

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

# --- 3. Left Sidebar Navigation ---
st.sidebar.title("📚 Navigation")
active_page = st.sidebar.radio(
    "Go to Section",
    [
        "1. Recommendations (Combined Toggles)",
        "2. Model & Architecture Lab (10 Models + 5 Options)",
        "3. Benchmark & Family Insights",
    ],
)
st.sidebar.markdown("---")

available_uids = sorted(list(data["default_top50"].keys()))
author_options = data["all_authors"]
book_dropdown_map = data["all_book_options"]
available_countries = sorted(list({c for c, _ in data["demo_top50"].keys() if c}))

st.title("📚 Book Recommendation System")
st.caption("Toggle Any Combination of User-ID, Age, Country, Author, One Book, and Rating-Based Scoring")

# === PAGE 1: COMBINED TOGGLES ON FIRST PAGE ===
if active_page == "1. Recommendations (Combined Toggles)":
    st.subheader("Combine Any Option Using Toggle Switches")
    st.markdown("Turn ON one or more switches below (User-ID, Age, Country, Author, One Book, Rating-Based):")

    c1, c2, c3 = st.columns(3)
    c4, c5, c6 = st.columns(3)

    with c1:
        use_uid = st.toggle("Use User-ID", value=False)
        picked_uid = st.selectbox(
            "User-ID",
            options=available_uids,
            index=0,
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

    st.success(f"**Active Combination:** {active_signals}")
    st.dataframe(recs_df, use_container_width=True, hide_index=True)

    if use_uid and picked_uid in data["liked_map"]:
        with st.expander(f"View Past Liked Books for User {picked_uid}"):
            hist_isbns = [isbn for isbn, _ in data["liked_map"][picked_uid][:10]]
            st.dataframe(format_recs_df(hist_isbns, top_n=10), use_container_width=True, hide_index=True)

# === PAGE 2: MODEL & ARCHITECTURE LAB ===
elif active_page == "2. Model & Architecture Lab (10 Models + 5 Options)":
    st.subheader("Interactive Mode Switcher & 5-Architecture Lab")
    st.sidebar.subheader("Lab Controls")

    lab_mode = st.sidebar.radio(
        "Control Mode",
        ["Default (M8->M2->M1)", "Architecture Mode (5 Options)", "Model Switcher (All 10 Models)"],
    )

    sel_arch, sel_model = "opt1", "M8"
    if lab_mode == "Architecture Mode (5 Options)":
        sel_arch = st.sidebar.selectbox("Choose Architecture", list(ARCH_LABELS.keys()), format_func=lambda k: ARCH_LABELS[k])
        if sel_arch == "opt3":
            sel_model = st.sidebar.selectbox("Select Model for Lab", list(MODEL_LABELS.keys()), format_func=lambda k: MODEL_LABELS[k])
    elif lab_mode == "Model Switcher (All 10 Models)":
        sel_model = st.sidebar.selectbox("Select Model (M1–M10)", list(MODEL_LABELS.keys()), format_func=lambda k: MODEL_LABELS[k])

    lab_uid = st.sidebar.selectbox(
        "Target Reader (Cached User-ID)",
        available_uids,
        index=0,
        key="lab_uid",
        format_func=lambda u: f"User {u} ({len(data['liked_map'].get(u, []))} liked books)",
    )

    with st.sidebar.expander("Extra Convenience Flags", expanded=False):
        lab_topn = st.slider("Top-N", 5, 20, 10, key="lab_topn")
        lab_cap = st.number_input("Max Books per Author (0 = off)", 0, 10, 0, key="lab_cap")
        lab_shortlist = st.slider("Shortlist K (Option 2)", 50, 500, 300, step=50)
        lab_country = st.selectbox("Fallback Country", ["usa", "canada", "united kingdom", "germany", "australia", "india"], key="lab_c")
        lab_age = st.number_input("Fallback Age", 10, 100, 28, key="lab_age")

    mode_map = {
        "Default (M8->M2->M1)": "default",
        "Architecture Mode (5 Options)": "architecture",
        "Model Switcher (All 10 Models)": "model_switcher",
    }
    lab_df, lab_route = run_lab_recommender(
        selection_mode=mode_map[lab_mode],
        arch_key=sel_arch,
        model_key=sel_model,
        user_id=lab_uid,
        country=lab_country,
        age=lab_age,
        top_n=lab_topn,
        max_per_author=lab_cap if lab_cap > 0 else None,
        shortlist_k=lab_shortlist,
    )
    st.info(f"**Active Config:** {lab_route}")
    st.dataframe(lab_df, use_container_width=True, hide_index=True)

# === PAGE 3: BENCHMARK & FAMILY INSIGHTS ===
else:
    st.subheader("10-Model Offline Evaluation Benchmark (`@10`)")
    st.sidebar.info("Viewing offline evaluation results across all 10 models and 5 families.")

    if data["bench_df"] is not None:
        st.dataframe(data["bench_df"], use_container_width=True, hide_index=True)
    else:
        st.warning("`benchmark_10_models.csv` was not found in `book_rec_artifacts/`.")

    st.markdown(
        """
        ### Why the 3-Tier Cascade (`M8 -> M2 -> M1`) Was Chosen
        * **Primary Engine (`M8: Hybrid Ensemble`):** Combines **Author & Era Content (`45%`)**, **Item-KNN Co-Rating Similarity (`35%`)**, **Bayesian Rating Quality (`12%`)**, and **Log Engagement (`8%`)** to achieve the highest ranking accuracy (`HitRate@10 = 0.1707`, `NDCG@10 = 0.0619`) with broad catalog reach (`39.24%`).
        * **Cold-Start Tier (`M2: Demographic Popularity`):** Serves regionally and age-segmented bestsellers (`HitRate@10 = 0.0220`, `Catalog_Coverage = 0.0352`) for new users without rating history.
        * **Global Safety Net (`M1: Bayesian Popularity`):** Guarantees non-empty, high-confidence recommendations (`HitRate@10 = 0.0133`) when neither reading history nor demographic profile data is available.
        """
    )
import streamlit as st
import pandas as pd
import numpy as np
import re
import math
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from nltk.corpus import stopwords
import nltk

for resource in ['punkt', 'punkt_tab', 'stopwords']:
    try:
        path = f'tokenizers/{resource}' if 'punkt' in resource else f'corpora/{resource}'
        nltk.data.find(path)
    except LookupError:
        nltk.download(resource)

try:
    stop_words_nltk = set(stopwords.words('indonesian'))
except:
    stop_words_nltk = set()

additional_stopwords = {
    'yang', 'dan', 'di', 'ke', 'dari', 'pada', 'dengan', 'untuk', 'dalam',
    'oleh', 'sebagai', 'adalah', 'akan', 'telah', 'dapat', 'tidak', 'juga',
    'ini', 'itu', 'atau', 'serta', 'maka', 'jika', 'bila', 'agar', 'karena',
    'sehingga', 'sedangkan', 'namun', 'tetapi', 'kecuali', 'selain', 'antara',
    'sebelum', 'sesudah', 'setelah', 'selama', 'hingga', 'sampai', 'terhadap',
    'tentang', 'mengenai', 'bagi', 'tanpa', 'kini', 'saat', 'masa', 'waktu',
    'setiap', 'masing', 'seluruh', 'semua', 'beberapa', 'banyak', 'sedikit',
    'lebih', 'kurang', 'paling', 'sangat', 'amat', 'begitu', 'cukup', 'agak',
    'hampir', 'sekitar', 'kira', 'seperti', 'bagaikan', 'ibarat', 'bagai',
    'kami', 'kita', 'anda', 'mereka', 'dia', 'beliau', 'saya', 'situ', 'sini',
    'mana', 'siapa', 'apa', 'kapan', 'dimana', 'bagaimana', 'mengapa', 'kenapa'
}

ALL_STOPWORDS = stop_words_nltk.union(additional_stopwords)

factory = StemmerFactory()
stemmer = factory.create_stemmer()

def load_dataset():
    default_path = Path("Data/repository_unja_preprocessed_backup.csv")
    if default_path.exists():
        df = pd.read_csv(default_path, delimiter=";", quotechar='"')
    else:
        df = pd.DataFrame({
            "Link": ["https://repository.unja.ac.id/thesis/0"],
            "Info": ["Teknik Informatika"],
            "Judul": ["Contoh Skripsi"],
            "Penulis": ["Anon"],
            "Tahun": [2024],
            "Abstrak": ["Tidak ada abstrak."],
            "processed_text": ["contoh skripsi"],
        })

    required = ["Link", "Info", "Judul", "Penulis", "Tahun", "Abstrak", "processed_text"]
    for col in required:
        if col not in df.columns:
            df[col] = ""
    return df

@st.cache_data(show_spinner=False)
def build_tfidf(corpus):
    vec = TfidfVectorizer()
    mat = vec.fit_transform(corpus)
    sim = cosine_similarity(mat)
    return vec, mat, sim

def clean_text(text: str) -> str:
    if pd.isna(text):
        return ''
    
    text = str(text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def stem_tokens(tokens):
    return [stemmer.stem(token) for token in tokens if token]

def preprocess_query(query: str) -> str:
    text = clean_text(query)
    text = text.lower()
    tokens = text.split()
    tokens = [t for t in tokens if t not in ALL_STOPWORDS]
    tokens = stem_tokens(tokens)
    return ' '.join(tokens)

def search_df(df: pd.DataFrame, query: str) -> pd.DataFrame:
    if not query:
        return df.iloc[0:0]

    processed_query = preprocess_query(query)
    results_tfidf = df.iloc[0:0]

    try:
        tfidf_matrix = vec.transform(df["processed_text"])
        query_vec = vec.transform([processed_query])
        sim_scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
        pos_idx = np.where(sim_scores > 0)[0]

        if pos_idx.size:
            sorted_idx = pos_idx[np.argsort(sim_scores[pos_idx])[::-1]]
            results_tfidf = df.iloc[sorted_idx].copy()
            results_tfidf["SimilarityScore"] = sim_scores[sorted_idx]
            results_tfidf["Metode"] = "TF-IDF"
    except Exception as e:
        print("TF-IDF error:", e)

    q = query.lower()
    mask = (
        df["Judul"].str.lower().str.contains(q, na=False) |
        df["Abstrak"].str.lower().str.contains(q, na=False) |
        df["Penulis"].str.lower().str.contains(q, na=False) |
        df["Info"].str.lower().str.contains(q, na=False)
    )

    results_keyword = df[mask].copy()
    results_keyword["SimilarityScore"] = np.nan
    results_keyword["Metode"] = "Keyword"
    results_keyword = results_keyword.loc[~results_keyword.index.isin(results_tfidf.index)]

    return pd.concat([results_tfidf, results_keyword])

def get_recs(idx: int, sim_matrix, k: int = 6):
    scores = list(enumerate(sim_matrix[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:k + 1]
    return [i for i, _ in scores]

def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

st.set_page_config(
    page_title="📚 Sistem Rekomendasi Skripsi",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
    <style>
    .stButton>button:not(.st-bq) {
        border: 1px solid #e2e8f0;
        border-radius: 0.5rem;
        padding: 1rem;
        height: 200px;
        width: 100%;
        background-color: transparent;
        color: inherit;
        text-align: left;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        transition: box-shadow .2s ease;
        font-size: 0.92rem;
        white-space: pre-line;
        line-height: 1.35;
    }
    .stButton>button:not(.st-bq):hover {
        box-shadow: 0 4px 14px rgba(0,0,0,0.08);
        border-color: #cbd5e0;
        cursor: pointer;
    }
    .stButton>button:not(.st-bq):focus { border-color:#3182ce; }
    section[data-testid="stSidebar"] .stButton>button:not(.st-bq) {
        height:auto !important;
        padding:0.45rem 1rem !important;
        font-size:0.88rem !important;
        border-radius:0.375rem;
        white-space:normal;
    }
    section[data-testid="stSidebar"] .stButton>button:not(.st-bq):hover { box-shadow:none; }
    </style>
    """, unsafe_allow_html=True)

if "selected_idx" not in st.session_state:
    st.session_state.selected_idx = None
if "query" not in st.session_state:
    st.session_state.query = ""
if "page" not in st.session_state:
    st.session_state.page = 0

def update_query_cb():
    st.session_state.query = st.session_state.query_input
    st.session_state.selected_idx = None
    st.session_state.page = 0
    
def reset_app():
    st.session_state.selected_idx = None
    st.session_state.query = ""
    st.session_state.page = 0

df = load_dataset()
vec, mat, sim_mat = build_tfidf(df["processed_text"])

with st.sidebar:
    st.title("📚 Sistem Rekomendasi")

    if st.session_state.selected_idx is not None:
        if st.button("⬅️ Kembali ke Hasil"):
            st.session_state.selected_idx = None
            st.rerun()
    
    if st.button("🏠 Menu Utama"):
        reset_app()
        st.rerun()

    st.markdown("---")
    st.markdown(f"📊 **Total Skripsi:** {len(df):,}")

def render_home():
    st.markdown("""
        <div style='text-align:center;padding:4rem 0;'>
            <h1 style='font-size:3rem;margin-bottom:0.5rem;'>📚 Sistem Rekomendasi Skripsi</h1>
            <p style='font-size:1.2rem;color:#4a5568;'>🔍 Mulai dengan memasukkan kata kunci pada kotak pencarian di atas</p>
        </div>
        """, unsafe_allow_html=True)

def render_cards(indices):
    cols = st.columns(2)
    for i, idx in enumerate(indices):
        row = df.iloc[idx]
        meta_pt = f"👤 {row['Penulis']} • 📅 {row['Tahun']}"
        info_line = f"🏷️ {row['Info']}"
        label = f"{clean(row['Judul'])}\n\n{meta_pt}\n{info_line}"
        with cols[i % 2]:
            if st.button(label, key=f"btn_{idx}"):
                st.session_state.selected_idx = idx
                st.rerun()

def render_detail(idx):
    row = df.iloc[idx]
    st.header(f"📖 {clean(row['Judul'])}")
    st.write(f"**👤 Penulis:** {row['Penulis']}")
    st.write(f"**📅 Tahun:** {row['Tahun']}")
    st.write(f"**🏷️ Kategori:** {row['Info']}")

    if row["Link"]:
        st.markdown(f"🔗 [Buka Repository]({row['Link']})")

    st.subheader("📄 Abstrak")
    st.write(row["Abstrak"])

    rec_indices = get_recs(idx, sim_mat)
    if rec_indices:
        st.subheader("✨ Rekomendasi Skripsi Serupa")
        render_cards(rec_indices)

def render_results(results_df):
    indices = results_df.index.tolist()
    cards_per_page = 10
    total_pages = max(1, math.ceil(len(indices) / cards_per_page))
    current_page = st.session_state.page

    if current_page > total_pages - 1:
        st.session_state.page = current_page = 0

    start = current_page * cards_per_page
    end = start + cards_per_page
    page_indices = indices[start:end]

    st.markdown(
        f"<p style='color:#4a5568;margin:1rem 0;'>📊 Menampilkan {len(results_df)} hasil • 📄 Halaman {current_page + 1}/{total_pages}</p>",
        unsafe_allow_html=True)

    render_cards(page_indices)

    col_prev, col_mid, col_next = st.columns([1, 2, 1])
    with col_prev:
        if st.button("⬅️ Sebelumnya", disabled=current_page == 0):
            st.session_state.page -= 1
            st.rerun()
    with col_mid:
        st.markdown(f"<div style='text-align:center;'>📄 Halaman {current_page + 1} dari {total_pages}</div>", 
                   unsafe_allow_html=True)
    with col_next:
        if st.button("Berikutnya ➡️", disabled=current_page >= total_pages - 1):
            st.session_state.page += 1
            st.rerun()

st.text_input(
    "🔍 Cari skripsi...",
    value=st.session_state.query,
    key="query_input",
    on_change=update_query_cb,
    placeholder="💡 contoh: machine learning, spectrophotometer, data mining",
)

current_query = st.session_state.query

if st.session_state.selected_idx is not None:
    render_detail(st.session_state.selected_idx)
else:
    results = search_df(df, current_query)
    if current_query == "" or results.empty:
        render_home()
    else:
        render_results(results)
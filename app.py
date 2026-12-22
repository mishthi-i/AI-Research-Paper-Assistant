"""Streamlit UI: streamlit run app.py"""
import streamlit as st
import pandas as pd
import config
import core
import nlp
from comparison import compare_papers, ASPECTS

st.set_page_config(page_title="PaperPulse", page_icon="🧠", layout="wide")
st.markdown("""
<style>
header[data-testid="stHeader"]{background:transparent}
[data-testid="stToolbar"],[data-testid="stDecoration"],[data-testid="stAppDeployButton"],.stDeployButton{display:none!important}
.block-container{padding-top:1.5rem!important}
.stApp{background:linear-gradient(135deg,#1a1033 0%,#2b1055 45%,#0f3a5f 100%);color:#f4f1ff}
h1,h2,h3{color:#fff!important}
.hero{padding:1.4rem 1.8rem;border-radius:20px;margin-bottom:1rem;
 background:linear-gradient(90deg,#ff5f6d,#ffc371 40%,#38ef7d 75%,#11a6ff);color:#1a1033}
.hero h1{color:#1a1033!important;margin:0}
.card{background:rgba(255,255,255,.09);border:1px solid rgba(255,255,255,.18);
 border-radius:16px;padding:1rem 1.2rem;margin:.5rem 0}
.chip{display:inline-block;padding:.2rem .7rem;margin:.15rem;border-radius:999px;
 font-size:.85rem;font-weight:600;color:#1a1033}
.score{float:right;background:#38ef7d;color:#0b2a1a;border-radius:10px;padding:0 .6rem;font-weight:700}
button[data-baseweb="tab"]{font-size:1.05rem}
.stButton>button{background:linear-gradient(90deg,#ff5f6d,#ffc371);color:#1a1033;border:0;font-weight:700;border-radius:12px}
</style>
<div class="hero"><h1>🧠 PaperPulse</h1><div>AI Research Paper Intelligence — search, summarize, extract, compare</div></div>
""", unsafe_allow_html=True)

COLORS = ["#ffc371", "#38ef7d", "#6ec6ff", "#ff8fab", "#c7a6ff"]


def chips(items, color):
    return "".join(f'<span class="chip" style="background:{color}">{i}</span>' for i in items) or "—"


@st.cache_resource(show_spinner="Building / loading FAISS index…")
def paper_store(size): return core.get_paper_store(size)


with st.sidebar:
    st.header("⚙️ Settings")
    size = st.number_input("Dataset size", 100, 50000, config.DATASET_SIZE, 100)
    pdf = st.file_uploader("📄 Upload a PDF", type="pdf")
    if pdf and st.session_state.get("pdf_name") != pdf.name:
        with st.spinner("Processing PDF…"):
            text = core.extract_pdf_text(pdf)
            st.session_state.update(pdf_name=pdf.name, pdf_text=text,
                                    pdf_store=core.build_pdf_store(text, pdf.name.replace(" ", "_")))
    if "pdf_text" in st.session_state:
        st.success(f"{st.session_state.pdf_name}: {len(st.session_state.pdf_store.items)} chunks")

store = paper_store(size)
titles = [f"{p['id']} · {p['title'][:80]}" for p in store.items]


def pick_source(label, key, abstract_only=False):
    opts = ["Database paper"] + (["Uploaded PDF"] if "pdf_text" in st.session_state else [])
    src = st.radio(label, opts, horizontal=True, key=f"src_{key}")
    if src == "Uploaded PDF":
        return st.session_state.pdf_text
    p = store.items[titles.index(st.selectbox("Paper", titles, key=f"sel_{key}"))]
    return p["abstract"] if abstract_only else f"{p['title']}. {p['abstract']}"


t1, t2, t3, t4, t5 = st.tabs(["🔎 Search", "📝 Summary", "🏷️ Keywords", "@ Entities", "⚖️ Compare"])

with t1:
    q = st.text_input("Ask anything about ML research", placeholder="contrastive learning for images")
    scope = st.radio("Search in", ["Database"] + (["Uploaded PDF"] if "pdf_text" in st.session_state else []), horizontal=True)
    k = st.slider("Results", 1, 15, 5)
    if q:
        res = (store if scope == "Database" else st.session_state.pdf_store).search(q, k)
        for r in res:
            body = f"<b>{r['title']}</b><br>{r['abstract'][:350]}…" if "title" in r else r["text"]
            st.markdown(f'<div class="card"><span class="score">{r["score"]:.3f}</span>{body}</div>', unsafe_allow_html=True)

with t2:
    text = pick_source("Source", "sum", abstract_only=True)
    if st.button("Summarize", key="b_sum"):
        with st.spinner("BART is reading…"):
            draft = nlp.summarize(text)
        st.markdown(f'<div class="card"><b>BART summary</b><br>{draft}</div>', unsafe_allow_html=True)
        if config.GROQ_API_KEY:
            try:
                with st.spinner("Llama is refining…"):
                    refined = nlp.polish_summary(text, draft)
                st.markdown('<div class="card" style="border-left:6px solid #38ef7d"><b> Refined summary</b></div>', unsafe_allow_html=True)
                st.markdown(refined)
            except Exception as e:
                st.error(str(e))

with t3:
    text = pick_source("Source", "kw")
    n = st.slider("Keywords", 5, 20, 10)
    if st.button("Extract keywords", key="b_kw"):
        kws = nlp.extract_keywords(text, n)
        st.markdown(f'<div class="card">{"".join(f"<span class=chip style=background:{COLORS[i%5]}>{k} · {s}</span>" for i,(k,s) in enumerate(kws))}</div>', unsafe_allow_html=True)
        st.bar_chart(pd.DataFrame(kws, columns=["keyword", "relevance"]).set_index("keyword"))

with t4:
    text = pick_source("Source", "ner")
    if st.button("Extract entities", key="b_ner"):
        with st.spinner("Tagging entities…"):
            ents = nlp.extract_entities(text)
        for i, (cat, vals) in enumerate(ents.items()):
            st.markdown(f'<div class="card"><b>{cat}</b><br>{chips(vals, COLORS[i%5])}</div>', unsafe_allow_html=True)

with t5:
    c1, c2 = st.columns(2)
    with c1: a = pick_source("Paper A", "a")
    with c2: b = pick_source("Paper B", "b")
    if st.button("Compare papers", key="b_cmp"):
        try:
            with st.spinner("Comparing papers…"):
                r = compare_papers(a, b)
            for i, asp in enumerate(ASPECTS):
                v = r.get(asp, {})
                st.markdown(f"### {asp}")
                x, y = st.columns(2)
                x.markdown(f'<div class="card" style="border-left:6px solid {COLORS[0]}"><b>A</b><br>{v.get("paper_a","—")}</div>', unsafe_allow_html=True)
                y.markdown(f'<div class="card" style="border-left:6px solid {COLORS[2]}"><b>B</b><br>{v.get("paper_b","—")}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="card"><b>Verdict</b><br>{r.get("verdict","")}</div>', unsafe_allow_html=True)
        except Exception as e:
            st.error(str(e))
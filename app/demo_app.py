"""Streamlit demo:  streamlit run app/demo_app.py
Ask a question; see the answer, retrieved passages with rerank scores, version dates, the conflict warning and the gate decision."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import streamlit as st
from rageval.cli import build

st.set_page_config(page_title="RAG Evaluation Demo", layout="wide")
st.title("RAG demo: retrieval, conflicts and abstention")

@st.cache_resource(show_spinner="Loading indexes and models ...")
def pipeline(retriever, model, k, gate, conflicts): return build(retriever, model, k, gate, conflicts)

with st.sidebar:
    retriever = st.selectbox("Retriever", ["hybrid_rerank", "hybrid", "dense", "bm25"])
    model = st.selectbox("Generator", ["qwen1.5b", "qwen3b", "hf-qwen1.5b", "hf-qwen0.5b", "extractive"])
    k = st.slider("Passages to LLM (K)", 1, 8, 4)
    use_gate = st.checkbox("Confidence gate (abstain if top rerank score < tau)", True)
    gate = st.slider("tau", 0.0, 8.0, 2.64, 0.05) if use_gate and retriever == "hybrid_rerank" else None
    conflicts = st.checkbox("Version-aware conflict handling", True)
    examples = ["Who discovered Titan, and in which year?", "How many moons does Saturn have?", "How many people live on the International Space Station?",
                "What is the budget of the Artemis program's Orion capsule per seat?"]
    ex = st.selectbox("Example questions", [""] + examples)
q = st.text_input("Question", ex)
if q:
    res = pipeline(retriever, model, k, gate, conflicts).answer(q)
    st.subheader("Answer"); st.write(res.answer)
    if res.gated: st.warning("Abstained by the retrieval-confidence gate: the retrieved context looks insufficient.")
    if res.conflict.get("any"): st.error(f"Possible conflicting versions: {res.conflict.get('versions')}")
    st.subheader("Retrieved passages")
    for c, s in zip(res.chunks, res.scores):
        with st.expander(f"{c.title}  |  {c.date}  |  score {float(s):.2f}  |  {c.chunk_id}"): st.write(c.text)

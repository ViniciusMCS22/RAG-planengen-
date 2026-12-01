"""Interface web: streamlit run app.py"""

import html
import os

import anthropic
import streamlit as st

from rag import config
from rag.pipeline import ask, build_index, load_retriever
from rag.retriever import HybridRetriever

st.set_page_config(page_title="RAG com Claude", page_icon="📚", layout="wide")

MODES = {"hybrid": "Híbrida (vetorial + BM25)", "dense": "Só vetorial", "bm25": "Só BM25"}


@st.cache_resource(show_spinner="Carregando índice e modelo de embeddings...")
def get_retriever() -> HybridRetriever:
    return load_retriever()


def render_answer(answer) -> None:
    cited: list[str] = []
    parts = []
    for seg in answer.segments:
        parts.append(html.escape(seg.text))
        for c in seg.citations:
            if c.chunk_id not in cited:
                cited.append(c.chunk_id)
            n = cited.index(c.chunk_id) + 1
            parts.append(f"<sup title='{html.escape(c.cited_text, quote=True)}'>[{n}]</sup>")
    st.markdown("".join(parts).replace("\n", "<br>"), unsafe_allow_html=True)
    if cited:
        st.caption("Fontes (passe o mouse sobre [n] para ver o trecho citado): "
                   + " · ".join(f"[{i}] {c}" for i, c in enumerate(cited, 1)))


# ---------- Barra lateral ----------
with st.sidebar:
    st.header("⚙️ Configuração")
    k = st.slider("Chunks recuperados (top-k)", 1, 10, config.TOP_K)
    mode = st.radio("Modo de busca", list(MODES), format_func=MODES.get)
    if st.button("🔄 Reindexar documentos"):
        build_index()
        st.cache_resource.clear()
        st.success("Índice reconstruído!")

    retriever = get_retriever()
    sources = sorted({c.source for c in retriever.store.chunks})
    st.caption(f"**{len(sources)} documentos · {len(retriever.store.chunks)} chunks**")
    for s in sources:
        st.caption(f"• {s}")
    st.divider()
    st.caption(f"LLM: `{config.LLM_MODEL}`  \nEmbeddings: `{config.EMBEDDING_MODEL.split('/')[-1]}`")

# ---------- Página principal ----------
st.title("📚 Assistente de Políticas Internas")
st.write(
    "Pergunte sobre as políticas da **Planengen Engenharia Civil** (empresa fictícia). As respostas são geradas "
    "pelo Claude **apenas** com base nos documentos recuperados, com citações verificáveis."
)

examples = [
    "Quantos dias de home office posso fazer por semana?",
    "Qual o limite de reembolso para refeições em viagem?",
    "Quais EPIs são obrigatórios no canteiro?",
    "Engenheiro residente pode fazer home office?",
]
for col, ex in zip(st.columns(len(examples)), examples):
    if col.button(ex, use_container_width=True):
        st.session_state.question = ex

question = st.text_input("Sua pergunta", key="question")

if question:
    if os.getenv("ANTHROPIC_API_KEY"):
        try:
            with st.spinner("Buscando e gerando resposta..."):
                result = ask(retriever, question, k=k, mode=mode)
        except anthropic.APIError as e:
            st.error(f"Erro na API do Claude: {e}")
            st.stop()
        hits = result.hits
        st.subheader("Resposta")
        render_answer(result.answer)
        m1, m2, m3 = st.columns(3)
        m1.metric("Recuperação", f"{result.retrieval_ms:.0f} ms")
        m2.metric("Geração", f"{result.generation_ms / 1000:.1f} s")
        m3.metric("Tokens (in / out)", f"{result.answer.input_tokens} / {result.answer.output_tokens}")
    else:
        st.warning("Defina `ANTHROPIC_API_KEY` no arquivo `.env` para gerar respostas. "
                   "Abaixo, só a etapa de recuperação:")
        hits = retriever.search(question, k=k, mode=mode)

    with st.expander(f"🔎 Chunks recuperados ({len(hits)}) — transparência do pipeline"):
        for i, h in enumerate(hits, 1):
            st.markdown(f"**{i}. `{h.chunk.id}`** — RRF `{h.score:.4f}` · "
                        f"vetorial #{h.dense_rank} · BM25 #{h.bm25_rank}")
            st.text(h.chunk.text)

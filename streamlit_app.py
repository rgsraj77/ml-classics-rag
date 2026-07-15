"""ML Classics RAG Search — Streamlit app.

Retrieval (BM25 / VSM / RRF hybrid) runs live and free.
LLM answer generation is optional and bring-your-own-key: the key is used for
the single request and never stored.
"""

import os

import streamlit as st

from src.retrieval import HybridRetriever, load_chunks
from src.generation import generate_answer

DATA_PATH = os.path.join(os.path.dirname(__file__), 'data', 'clean_chunks.csv')

EXAMPLE_QUERIES = [
    'How does multi-head attention work in the Transformer?',
    'Why does batch normalization make training faster?',
    'How does LoRA reduce the number of trainable parameters?',
    'What loss is used to train denoising diffusion models?',
    'How does BERT pre-training differ from GPT-style language modelling?',
    'Why do residual connections help train very deep networks?',
]

st.set_page_config(page_title='ML Classics RAG Search', page_icon='🔎',
                   layout='wide')


@st.cache_resource(show_spinner='Building retrieval indexes…')
def get_retriever():
    chunks = load_chunks(DATA_PATH)
    return chunks, HybridRetriever(chunks)


chunks, retriever = get_retriever()
n_docs = len({c['doc_id'] for c in chunks})

st.title('🔎 ML Classics RAG Search')
st.markdown(
    f"""
Semantic search over **{n_docs} seminal machine-learning papers**
({len(chunks)} section-level chunks) — from *Attention Is All You Need* and
BERT to diffusion models, LoRA and chain-of-thought. Hybrid retrieval:
**BM25 + TF-IDF vector space model fused via Reciprocal Rank Fusion (RRF)**,
with ML-vocabulary query expansion and section-title boosting.

Evaluated on its original policy corpus (40-query Cranfield-style test
collection), this pipeline reached **MRR@10 0.79**, and its RAG answers scored
**0.97 faithfulness / 0.93 answer relevancy** (RAGAS, independent LLM judge).
"""
)

if 'query' not in st.session_state:
    st.session_state.query = ''


def _use_example():
    st.session_state.query = st.session_state.example_pick


col_q, col_m = st.columns([4, 1])
with col_q:
    query = st.text_input(
        'Ask a question about a classic ML paper',
        key='query',
        placeholder='e.g. How does multi-head attention work?',
    )
with col_m:
    model = st.radio('Retrieval model', ['RRF', 'BM25', 'VSM'], index=0)

st.selectbox(
    'Or pick an example question',
    [''] + EXAMPLE_QUERIES,
    key='example_pick',
    on_change=_use_example,
    label_visibility='collapsed',
    format_func=lambda x: x if x else '💡 Pick an example question…',
)

if query and query.strip():
    hits = retriever.retrieve(query.strip(), model=model.lower())
    if not hits:
        st.info('No relevant content found for this query.')
    else:
        st.subheader('Retrieved passages')
        for h in hits:
            snippet = h['text'][:450].replace('\n', ' ')
            st.markdown(
                f"**{h['rank']}. {h['source_title']}**  \n"
                f"*{h['doc_id']}* · pages {h['page_start']}–{h['page_end']} · "
                f"score `{h['score']:.4f}`\n"
                f"> {snippet}…"
            )
            st.divider()

    with st.expander('✨ Optional: generate a grounded answer (bring your own key)'):
        st.caption('Retrieval above is free. To also generate a written answer, '
                   'paste your own OpenAI API key — it is used for this single '
                   'request and never stored.')
        api_key = st.text_input('OpenAI API key', type='password',
                                placeholder='sk-…')
        if st.button('Generate answer', type='primary'):
            if not api_key.strip():
                st.warning('Please paste an API key first.')
            elif not hits:
                st.warning('No retrieved content to generate from.')
            else:
                with st.spinner('Generating…'):
                    text, citations = generate_answer(
                        query.strip(), hits, api_key.strip())
                st.markdown(text)
                if citations:
                    st.markdown('**Sources**')
                    for c in citations:
                        st.markdown(
                            f"[{c['number']}] {c['source_title']} "
                            f"(pp. {c['pages']}) — *{c['document']}*")

st.markdown('---')
st.caption(
    'Built by [Raj Guru Suwalka](https://raj-suwalka.netlify.app) · '
    '[GitHub](https://github.com/rgsraj77) · '
    'Corpus: open-access papers from [arXiv.org](https://arxiv.org).'
)

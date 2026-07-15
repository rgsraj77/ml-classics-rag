# 🔎 ML Classics RAG Search

A retrieval-augmented generation (RAG) system for semantic search across
**20 seminal machine-learning papers** — from *Attention Is All You Need* and
BERT to diffusion models, LoRA and chain-of-thought prompting.

**▶ Live demo: [ml-classics-rag.streamlit.app](https://ml-classics-rag.streamlit.app/)**

Type a question ("How does multi-head attention work?") and get ranked,
cited passages from the papers — plus an optional LLM-generated answer
grounded in the retrieved context.

## How it works

```
PDFs ─► ingestion (PyMuPDF / pdfplumber) ─► cleaning ─► section-level chunking
                                                              │
        query ─► ML-vocabulary synonym expansion ─► BM25 ─┐   ▼
                                                          ├─► RRF fusion ─► ranked passages
                                                  TF-IDF ─┘        │
                                                                   ▼ (optional, BYO key)
                                                LLM answer grounded in top chunks, with citations
```

- **Hybrid retrieval:** BM25 (k1=1.2, b=0.5) + TF-IDF vector space model,
  fused with Reciprocal Rank Fusion (k=60)
- **Query expansion:** controlled ML-vocabulary synonym map
  (attention → self-attention/multi-head, diffusion → denoising, …)
- **Section-title boosting:** headings prepended to indexed text as a soft
  field boost
- **Generation (optional):** grounded answers with numbered citations via
  OpenAI `gpt-4o-mini` — strictly bring-your-own-key, never stored

## Evaluation

The pipeline was built and evaluated on a 20-document university policy corpus
with a 40-query Cranfield-style test collection (230 graded relevance
judgements); this demo runs the identical pipeline over the ML-papers corpus.

Classical IR metrics (cutoff 10):

| Model | P@10 | MRR@10 | R@10 | nDCG@10 |
|-------|------|--------|------|---------|
| BM25  | 0.280 | **0.786** | 0.609 | **0.589** |
| VSM   | 0.295 | 0.673 | 0.632 | 0.546 |
| RRF   | 0.295 | 0.761 | **0.639** | 0.588 |

RAG answer quality (RAGAS framework, Gemini 2.5 Flash as independent judge,
GPT-4o-mini as generator):

| Model | Faithfulness | Answer relevancy | Context utilization |
|-------|--------------|------------------|---------------------|
| BM25  | 0.965 | 0.908 | **0.665** |
| VSM   | 0.943 | 0.912 | 0.591 |
| RRF   | **0.974** | **0.926** | 0.629 |

## Corpus

20 open-access papers from [arXiv.org](https://arxiv.org) (470 section-level
chunks): Attention Is All You Need · BERT · GPT-3 · ResNet · Adam · Dropout ·
Batch Normalization · word2vec · RAG · LoRA · DDPM · CLIP · VGG · GAN ·
Seq2Seq · XGBoost · U-Net · DQN (Atari) · ViT · Chain-of-Thought.
The app shows short cited snippets and links back to the source papers.

## Run locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Rebuild the corpus over any PDFs

The preprocessing pipeline is corpus-agnostic — point it at a folder of PDFs:

```bash
pip install pymupdf pdfplumber tqdm   # preprocessing extras
python -m src.preprocess data/pdfs data/clean_chunks.csv
```

## Project structure

```
streamlit_app.py       # UI
src/
  retrieval.py         # tokenisation, synonym expansion, BM25/VSM/RRF indexes
  generation.py        # grounded answer generation (BYO OpenAI key)
  preprocess.py        # PDF -> cleaned section-level chunks (CLI)
data/
  clean_chunks.csv     # the indexed corpus
```

## Author

**Raj Guru Suwalka** — MSc Data Science & AI, Queen Mary University of London
· [Portfolio](https://raj-suwalka.netlify.app)
· [LinkedIn](https://www.linkedin.com/in/raj-guru-suwalka)

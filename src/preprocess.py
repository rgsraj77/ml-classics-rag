"""Corpus-agnostic PDF -> section-level chunks pipeline.

Ported from the original coursework notebook:
1. Ingest PDFs (PyMuPDF first, pdfplumber fallback for scanned-looking pages)
2. Clean text (page numbers, repeated headers/footers, hyphenation, whitespace)
3. Build section-level chunks from detected headings (numeric + appendix,
   with a paragraph-heading fallback, then a full-document fallback)
4. Export a chunk-level CSV ready for indexing

Usage:
    python -m src.preprocess <pdf_dir> <output_csv>
    e.g. python -m src.preprocess data/pdfs data/clean_chunks.csv
"""

import os
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import fitz  # PyMuPDF
import pandas as pd
import pdfplumber
from tqdm.auto import tqdm

# ----------------------------------------------------------------- ingestion

def extract_pdf_pages_pymupdf(pdf_path: str) -> List[dict]:
    doc = fitz.open(pdf_path)
    doc_id = os.path.splitext(os.path.basename(pdf_path))[0]
    records = []
    for i in range(len(doc)):
        text = doc[i].get_text("text") or ""
        records.append({
            "doc_id": doc_id,
            "file_name": os.path.basename(pdf_path),
            "page_num": i + 1,
            "text": text,
        })
    doc.close()
    return records


def extract_pdf_pages_pdfplumber(pdf_path: str) -> List[dict]:
    doc_id = os.path.splitext(os.path.basename(pdf_path))[0]
    records = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            records.append({
                "doc_id": doc_id,
                "file_name": os.path.basename(pdf_path),
                "page_num": i + 1,
                "text": text,
            })
    return records


def is_probably_scanned(page_text: str, min_chars: int = 80,
                        min_alpha_ratio: float = 0.35) -> bool:
    if not isinstance(page_text, str):
        return True
    compact = re.sub(r"\s+", "", page_text)
    if len(compact) < min_chars:
        return True
    alpha_ratio = sum(ch.isalpha() for ch in compact) / max(1, len(compact))
    return alpha_ratio < min_alpha_ratio


def ingest_pdf(pdf_path: str) -> List[dict]:
    recs = extract_pdf_pages_pymupdf(pdf_path)
    empty_ratio = sum(is_probably_scanned(r["text"]) for r in recs) / max(1, len(recs))
    if empty_ratio > 0.6:
        recs = extract_pdf_pages_pdfplumber(pdf_path)
    return recs

# ------------------------------------------------------------------ cleaning

PAGE_LABEL_RE = re.compile(r"^\s*page\s+\d+(\s+of\s+\d+)?\s*$", re.I)
PAGE_OF_RE = re.compile(r"^\s*\d+\s+of\s+\d+\s*$", re.I)
BARE_NUM_RE = re.compile(r"^\s*\d{1,4}\s*$")


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def fix_hyphenation(text: str) -> str:
    return re.sub(r"(\w)-\n(\w)", r"\1\2", text)


def normalize_newlines_keep_lines(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = "\n".join(ln.strip() for ln in text.split("\n"))
    return text.strip()


def collapse_whitespace_keep_newlines(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


def is_obvious_page_number_line(line: str) -> bool:
    s = (line or "").strip()
    if not s:
        return False
    return PAGE_LABEL_RE.match(s) is not None or PAGE_OF_RE.match(s) is not None


def is_bare_number_line(line: str) -> bool:
    s = (line or "").strip()
    if not s:
        return False
    return BARE_NUM_RE.match(s) is not None


def remove_boundary_page_number_lines(text: str, boundary_window: int = 3) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    nonblank_idx = [i for i, ln in enumerate(lines) if ln.strip()]
    if not nonblank_idx:
        return ""
    boundary_idxs = set(nonblank_idx[:boundary_window]) | set(nonblank_idx[-boundary_window:])
    kept = []
    for i, ln in enumerate(lines):
        s = ln.strip()
        if not s:
            kept.append(ln)
            continue
        if is_obvious_page_number_line(s):
            continue
        if i in boundary_idxs and is_bare_number_line(s):
            continue
        kept.append(ln)
    return "\n".join(kept).strip()


def basic_clean(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = normalize_unicode(text)
    text = fix_hyphenation(text)
    text = normalize_newlines_keep_lines(text)
    text = remove_boundary_page_number_lines(text, boundary_window=3)
    text = collapse_whitespace_keep_newlines(text)
    return text


def get_repeated_lines_for_doc(doc_df: pd.DataFrame, min_len=12, freq_ratio=0.4):
    pages = doc_df.sort_values("page_num")["text"].fillna("").tolist()
    n_pages = max(1, len(pages))
    line_counts = Counter()
    for page_text in pages:
        page_text = normalize_unicode(page_text)
        page_text = normalize_newlines_keep_lines(page_text)
        page_text = remove_boundary_page_number_lines(page_text, boundary_window=3)
        raw_lines = [ln.strip() for ln in page_text.split("\n")]
        raw_lines = [ln for ln in raw_lines if ln and len(ln) >= min_len]
        for ln in set(raw_lines):
            line_counts[ln] += 1
    threshold = max(2, int(freq_ratio * n_pages))
    return {ln for ln, c in line_counts.items() if c >= threshold}


def remove_lines(text: str, banned_lines: set) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    text = normalize_unicode(text)
    text = normalize_newlines_keep_lines(text)
    lines = text.split("\n")
    nonblank_idx = [i for i, ln in enumerate(lines) if ln.strip()]
    boundary_idxs = set(nonblank_idx[:3]) | set(nonblank_idx[-3:])
    kept = []
    for i, ln in enumerate(lines):
        s = ln.strip()
        if not s:
            kept.append(ln)
            continue
        if is_obvious_page_number_line(s):
            continue
        if i in boundary_idxs and is_bare_number_line(s):
            continue
        if s in banned_lines:
            continue
        kept.append(ln)
    return "\n".join(kept).strip()

# ------------------------------------------------------------- section build

_ZW = re.compile("[​-‍﻿]")
_WS = re.compile(r"\s+")


def _clean_line(line: str) -> str:
    if not isinstance(line, str):
        return ""
    line = line.replace(" ", " ")
    line = _ZW.sub("", line)
    line = line.strip()
    line = _WS.sub(" ", line)
    line = re.sub(r"^(\d+)\s+\.", r"\1.", line)
    line = re.sub(r"^(\d+)\.([A-Za-z(\[])", r"\1. \2", line)
    return line


def normalize_lines(page_text: str) -> List[str]:
    raw = (page_text or "").split("\n")
    lines = [_clean_line(x) for x in raw]
    return [x for x in lines if x]


def normalize_lines_keep_blanks(page_text: str) -> List[Optional[str]]:
    raw = (page_text or "").split("\n")
    out: List[Optional[str]] = []
    for x in raw:
        cl = _clean_line(x)
        out.append(cl if cl else None)
    return out


MAJOR_HEADING_DOT = re.compile(r"^\d+\.\s*\S")          # "2. Method"
MAJOR_HEADING_NODOT = re.compile(r"^\d{1,2}\s+[A-Z]")   # "3 Model Architecture"
SUBCLAUSE_NUM = re.compile(r"^\d+\.\d+(\.\d+)*\b")      # "3.2", "3.2.1"
TOC_DOTS = re.compile(r"\.{3,}")
ENDS_WITH_PAGE = re.compile(r"\s\d+$")
BULLETISH = re.compile(r"^[•\-•]")
APPENDIX = re.compile(r"^(Appendix|APPENDIX)\b", re.I)
YEAR_LIKE_START = re.compile(r"^(19|20)\d{2}(\.|\s|$)")


def looks_like_numeric_major_heading(line: str) -> bool:
    line = _clean_line(line)
    if not line:
        return False
    if YEAR_LIKE_START.match(line):
        return False
    if TOC_DOTS.search(line):
        return False
    if (MAJOR_HEADING_DOT.match(line) or MAJOR_HEADING_NODOT.match(line)) \
            and ENDS_WITH_PAGE.search(line):
        return False
    if len(line) < 2 or len(line) > 160:
        return False
    if SUBCLAUSE_NUM.match(line):
        return False
    return bool(MAJOR_HEADING_DOT.match(line) or MAJOR_HEADING_NODOT.match(line))


def looks_like_appendix_heading(line: str) -> bool:
    line = _clean_line(line)
    if not line:
        return False
    if len(line) < 6 or len(line) > 180:
        return False
    return bool(APPENDIX.match(line))


NUM_ONLY = re.compile(r"^\d+$")
DOT_ONLY = re.compile(r"^\.$")
NUM_DOT = re.compile(r"^\d+\.$")


def _maybe_join_split_numeric_heading(lines: List[str]) -> List[str]:
    out: List[str] = []
    i = 0

    def is_title_line(s: str) -> bool:
        s = _clean_line(s)
        if not s:
            return False
        if BULLETISH.match(s):
            return False
        if SUBCLAUSE_NUM.match(s):
            return False
        if re.fullmatch(r"\d+(\.\d+)*", s):
            return False
        if not re.match(r"^[A-Z(\[]", s):
            return False
        return True

    while i < len(lines):
        a = _clean_line(lines[i])
        if NUM_ONLY.match(a) and i + 2 < len(lines):
            b = _clean_line(lines[i + 1])
            c = _clean_line(lines[i + 2])
            if DOT_ONLY.match(b) and is_title_line(c):
                out.append(f"{a}. {c}")
                i += 3
                continue
        if NUM_DOT.match(a) and i + 1 < len(lines):
            b = _clean_line(lines[i + 1])
            if is_title_line(b):
                out.append(f"{a.rstrip('.')}. {b}")
                i += 2
                continue
        if NUM_ONLY.match(a) and i + 1 < len(lines):
            b = _clean_line(lines[i + 1])
            if is_title_line(b):
                out.append(f"{a}. {b}")
                i += 2
                continue
        out.append(a)
        i += 1
    return [x for x in out if x]


_INLINE_HEADING_DOT = re.compile(r"(?<=[\.\)\]])\s+(\d+\.\s+[A-Z])")
_INLINE_HEADING_NODOT = re.compile(r"(?<=[\.\)\]])\s+(\d{1,2}\s+[A-Z])")
_INLINE_HEADING_AFTER_WORD = re.compile(r"(?<=[a-z])\s+(\d+\.\s+[A-Z])")


def _insert_heading_breaks(text: str) -> str:
    if not isinstance(text, str) or not text:
        return ""
    text = _INLINE_HEADING_DOT.sub(r"\n\1", text)
    text = _INLINE_HEADING_NODOT.sub(r"\n\1", text)
    text = _INLINE_HEADING_AFTER_WORD.sub(r"\n\1", text)
    return text


STANDALONE_NUM_TOKEN = re.compile(r"^\d+\.$")
STANDALONE_ALPHA_TOKEN = re.compile(r"^[a-zA-Z]\)$")


def compute_repeated_lines(doc_df: pd.DataFrame, min_frac: float = 0.4,
                           max_len: int = 120) -> set:
    n_pages = doc_df["page_num"].nunique()
    if n_pages <= 1:
        return set()
    line_page_count = Counter()
    for _, row in doc_df.iterrows():
        for ln in set(normalize_lines(row.get("clean_text", "") or "")):
            if len(ln) > max_len:
                continue
            if looks_like_appendix_heading(ln) or looks_like_numeric_major_heading(ln):
                continue
            if STANDALONE_NUM_TOKEN.fullmatch(ln):
                continue
            if STANDALONE_ALPHA_TOKEN.fullmatch(ln):
                continue
            line_page_count[ln] += 1
    thresh = max(2, int(n_pages * min_frac))
    return {ln for ln, c in line_page_count.items() if c >= thresh}


def normalize_lines_without_headers(page_text: str, repeated_lines: set) -> List[str]:
    lines = normalize_lines(page_text)
    if not repeated_lines:
        return lines
    return [ln for ln in lines if ln not in repeated_lines]


def normalize_lines_keep_blanks_without_headers(
        page_text: str, repeated_lines: set) -> List[Optional[str]]:
    lines = normalize_lines_keep_blanks(page_text)
    if not repeated_lines:
        return lines
    return [None if (ln is not None and ln in repeated_lines) else ln for ln in lines]


def _is_fallback_heading(candidate: str, next_line: Optional[str]) -> bool:
    s = _clean_line(candidate)
    if not s:
        return False
    if re.match(r"^(19|20)\d{2}\.", s):
        return False
    if len(s) < 3 or len(s) > 110:
        return False
    if BULLETISH.match(s):
        return False
    if SUBCLAUSE_NUM.match(s) or looks_like_numeric_major_heading(s):
        return False
    if s.endswith("."):
        return False
    words = s.split()
    if len(words) >= 2:
        cap_words = sum(1 for w in words if w[:1].isupper())
        if cap_words / len(words) < 0.4:
            return False
    return True


@dataclass
class SectionBuffer:
    doc_id: str
    section_title: str
    parts: List[Tuple[int, str]]


def _flush(buf: SectionBuffer, blocks: List[Dict[str, Any]]):
    if not buf.parts:
        return
    pages = [p for p, _ in buf.parts]
    section_text = "\n".join(t for _, t in buf.parts).strip()
    if not section_text:
        return
    blocks.append({
        "doc_id": buf.doc_id,
        "section_title": buf.section_title,
        "page_start": min(pages),
        "page_end": max(pages),
        "section_text": section_text,
        "n_words": len(section_text.split()),
    })


def _full_document_block(doc_df: pd.DataFrame,
                         title_fallback: str = "FULL_DOCUMENT") -> List[Dict[str, Any]]:
    doc_df = doc_df.sort_values("page_num").reset_index(drop=True)
    doc_id = str(doc_df["doc_id"].iloc[0])
    full_parts: List[Tuple[int, str]] = []
    for _, row in doc_df.iterrows():
        page_num = int(row["page_num"])
        page_text = (row.get("clean_text", "") or "").strip()
        if not page_text:
            continue
        for ln in normalize_lines(page_text):
            full_parts.append((page_num, ln))
    if not full_parts:
        return []
    pages = [p for p, _ in full_parts]
    section_text = "\n".join(t for _, t in full_parts).strip()
    return [{
        "doc_id": doc_id,
        "section_title": title_fallback,
        "page_start": min(pages),
        "page_end": max(pages),
        "section_text": section_text,
        "n_words": len(section_text.split()),
    }]


def _build_sections_numeric_plus_appendix(
        doc_df: pd.DataFrame, title_fallback: str,
        header_footer_min_frac: float) -> Tuple[List[Dict[str, Any]], int]:
    doc_df = doc_df.sort_values("page_num").reset_index(drop=True)
    doc_id = str(doc_df["doc_id"].iloc[0])
    repeated = compute_repeated_lines(doc_df, min_frac=header_footer_min_frac)

    blocks: List[Dict[str, Any]] = []
    current = SectionBuffer(doc_id=doc_id, section_title=title_fallback, parts=[])
    major_count = 0
    in_appendix = False

    for _, row in doc_df.iterrows():
        page_num = int(row["page_num"])
        page_text = _insert_heading_breaks((row.get("clean_text", "") or "")).strip()
        if not page_text:
            continue
        lines = normalize_lines_without_headers(page_text, repeated)
        if lines:
            if re.fullmatch(r"\d{1,4}", lines[0]):
                lines = lines[1:]
            if lines and re.fullmatch(r"\d{1,4}", lines[-1]):
                lines = lines[:-1]
        lines = _maybe_join_split_numeric_heading(lines)

        for ln in lines:
            ln = _clean_line(ln)
            if looks_like_appendix_heading(ln):
                _flush(current, blocks)
                current = SectionBuffer(doc_id=doc_id, section_title=ln,
                                        parts=[(page_num, ln)])
                in_appendix = True
                major_count += 1
                continue
            if (not in_appendix) and looks_like_numeric_major_heading(ln):
                _flush(current, blocks)
                current = SectionBuffer(doc_id=doc_id, section_title=ln,
                                        parts=[(page_num, ln)])
                major_count += 1
            else:
                current.parts.append((page_num, ln))

    _flush(current, blocks)
    return blocks, major_count


def _build_sections_fallback_paragraph_headings(
        doc_df: pd.DataFrame, title_fallback: str,
        header_footer_min_frac: float) -> List[Dict[str, Any]]:
    doc_df = doc_df.sort_values("page_num").reset_index(drop=True)
    doc_id = str(doc_df["doc_id"].iloc[0])
    repeated = compute_repeated_lines(doc_df, min_frac=header_footer_min_frac)

    blocks: List[Dict[str, Any]] = []
    current = SectionBuffer(doc_id=doc_id, section_title=title_fallback, parts=[])

    for _, row in doc_df.iterrows():
        page_num = int(row["page_num"])
        page_text = (row.get("clean_text", "") or "").strip()
        if not page_text:
            continue
        lines = normalize_lines_keep_blanks_without_headers(page_text, repeated)

        nonblank = [i for i, x in enumerate(lines) if x is not None]
        if nonblank:
            first_i, last_i = nonblank[0], nonblank[-1]
            if isinstance(lines[first_i], str) and re.fullmatch(r"\d{1,4}", lines[first_i].strip()):
                lines[first_i] = None
            if isinstance(lines[last_i], str) and re.fullmatch(r"\d{1,4}", lines[last_i].strip()):
                lines[last_i] = None

        prev_blank = True

        def next_nonblank(idx: int) -> Optional[str]:
            j = idx + 1
            while j < len(lines):
                if lines[j] is not None:
                    return lines[j]
                j += 1
            return None

        for i, ln in enumerate(lines):
            if ln is None:
                prev_blank = True
                continue
            if prev_blank and _is_fallback_heading(ln, next_nonblank(i)):
                h = _clean_line(ln)
                _flush(current, blocks)
                current = SectionBuffer(doc_id=doc_id, section_title=h,
                                        parts=[(page_num, h)])
                prev_blank = False
                continue
            current.parts.append((page_num, _clean_line(ln)))
            prev_blank = False

    _flush(current, blocks)
    return blocks


def build_sections_across_pages(
        doc_df: pd.DataFrame, title_fallback: str = "PREAMBLE",
        header_footer_min_frac: float = 0.4) -> List[Dict[str, Any]]:
    doc_df = doc_df.sort_values("page_num").reset_index(drop=True)
    assert doc_df["doc_id"].nunique() == 1

    blocks, major_count = _build_sections_numeric_plus_appendix(
        doc_df, title_fallback=title_fallback,
        header_footer_min_frac=header_footer_min_frac)

    if major_count == 0:
        blocks = _build_sections_fallback_paragraph_headings(
            doc_df, title_fallback=title_fallback,
            header_footer_min_frac=header_footer_min_frac)

    if (not blocks or len(blocks) == 1
            or all(str(b.get("section_title", "")).strip() in {"", "PREAMBLE"}
                   for b in blocks)):
        return _full_document_block(doc_df, title_fallback="FULL_DOCUMENT")
    return blocks

# --------------------------------------------------------------------- main

def build_all_chunks(df_all_pages: pd.DataFrame,
                     header_footer_min_frac: float = 0.4,
                     min_keep_words: int = 20) -> pd.DataFrame:
    all_chunks: List[Dict[str, Any]] = []
    for doc_id, df_doc in df_all_pages.groupby("doc_id"):
        sec_blocks = build_sections_across_pages(
            df_doc, title_fallback="PREAMBLE",
            header_footer_min_frac=header_footer_min_frac)
        for idx, sec in enumerate(sec_blocks):
            chunk_text = sec["section_text"].strip()
            if not chunk_text:
                continue
            all_chunks.append({
                "doc_id": sec["doc_id"],
                "section_title": sec["section_title"],
                "page_start": sec["page_start"],
                "page_end": sec["page_end"],
                "n_words": len(chunk_text.split()),
                "chunk_text": chunk_text,
                "chunk_id": (f"{doc_id}::p{sec['page_start']:03d}-"
                             f"p{sec['page_end']:03d}::s0000"),
            })
    df_chunks = pd.DataFrame(all_chunks)
    if not df_chunks.empty:
        df_chunks = df_chunks[df_chunks["n_words"] >= min_keep_words].reset_index(drop=True)
    return df_chunks


def run(pdf_dir: str, output_csv: str) -> pd.DataFrame:
    pdf_paths = sorted(
        os.path.join(pdf_dir, f) for f in os.listdir(pdf_dir)
        if f.lower().endswith(".pdf")
    )
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found in {pdf_dir}")

    print(f"Ingesting {len(pdf_paths)} PDFs from {pdf_dir}")
    all_records = []
    for path in tqdm(pdf_paths, desc="Ingesting PDFs"):
        all_records.extend(ingest_pdf(path))
    df_pages = pd.DataFrame(all_records)

    banned_by_doc = {
        doc_id: get_repeated_lines_for_doc(g, min_len=12, freq_ratio=0.4)
        for doc_id, g in df_pages.groupby("doc_id")
    }
    df_pages["text_no_boilerplate"] = df_pages.apply(
        lambda row: remove_lines(row["text"], banned_by_doc.get(row["doc_id"], set())),
        axis=1,
    )
    df_pages["clean_text"] = df_pages["text_no_boilerplate"].apply(basic_clean)

    df_chunks = build_all_chunks(df_pages)
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    df_chunks.to_csv(output_csv, index=False)

    print(f"\nDocuments: {df_pages['doc_id'].nunique()}")
    print(f"Pages:     {len(df_pages)}")
    print(f"Chunks:    {len(df_chunks)}  (>= 20 words)")
    print(f"Saved ->   {output_csv}")
    return df_chunks


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    run(sys.argv[1], sys.argv[2])

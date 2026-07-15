"""LLM answer generation for the QMUL Policy RAG system.

Generation is strictly bring-your-own-key: the user's OpenAI API key is used
for the single request and never stored or logged.
"""

from openai import OpenAI

DEFAULT_MODEL = 'gpt-4o-mini'
MAX_NEW_TOKENS = 500
MAX_CONTEXT_CHUNKS = 5
MAX_CHUNK_CHARS = 1200


def build_prompt(query, selected_chunks):
    context_parts = []
    for i, chunk in enumerate(selected_chunks, start=1):
        text = chunk['text'][:MAX_CHUNK_CHARS]
        context_parts.append(
            f"[{i}] {chunk['source_title']} "
            f"(pages {chunk['page_start']}-{chunk['page_end']})\n{text}\n"
        )
    return (
        'You are an expert assistant answering questions about seminal '
        'machine-learning research papers. '
        'Answer using ONLY the context below. '
        'Cite sources with [1], [2], etc. '
        'If the answer is not in the context, say: '
        '"I cannot find this information in the provided papers."\n\n'
        f'Context:\n{chr(10).join(context_parts)}\n'
        f'Question: {query}\nAnswer:'
    )


def generate_answer(query, retrieved_chunks, api_key, model=DEFAULT_MODEL):
    """Full generation step: prompt the LLM with retrieved context.

    Returns (answer_text, citations) where citations is a list of dicts.
    """
    selected = retrieved_chunks[:MAX_CONTEXT_CHUNKS]
    if not selected:
        return 'No relevant policy content was retrieved for this question.', []

    client = OpenAI(api_key=api_key)
    prompt = build_prompt(query, selected)
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{'role': 'user', 'content': prompt}],
            max_tokens=MAX_NEW_TOKENS,
            temperature=0.1,
        )
        answer = response.choices[0].message.content.strip()
    except Exception as e:
        return f'Generation failed: {e}', []

    citations = [
        {
            'number': i + 1,
            'source_title': c['source_title'],
            'pages': f"{c['page_start']}-{c['page_end']}",
            'document': c['doc_id'],
        }
        for i, c in enumerate(selected)
    ]
    return answer, citations

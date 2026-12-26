---
name: llm-rag
description: >
  Build and optimize Retrieval-Augmented Generation (RAG) pipelines covering document loading,
  chunking strategies, embeddings, vector stores, hybrid search (BM25 + dense), cross-encoder
  reranking, and query transformation (HyDE, multi-query, step-back). Use when building
  knowledge-base Q&A, grounding LLM answers in private documents, or improving retrieval recall
  and precision. Upstream corpus curation belongs to `llm-data`, and RAGAS/evaluation internals
  belong to `llm-evaluation`.
---

# RAG (Retrieval-Augmented Generation)

Combine external document retrieval with LLM generation to deliver accurate, current, and
source-cited answers without retraining model weights.

```
User Query → [Query Transform] → [Hybrid Retriever (BM25 + Vector DB)]
                                        ↓
                                 [Reranker (top 20 → 3–5)]
                                        ↓
                               [Grounded LLM Generator] → Cited Answer
```

## When to Use

- Building Q&A or search over private, proprietary, or frequently changing documents
- Reducing hallucinations by grounding generation in verifiable source passages
- Requiring source citations and access-controlled retrieval
- Diagnosing or improving poor retrieval recall/precision in an existing RAG pipeline

## 1. Document Loading and Metadata

Attach source and ingestion metadata at load time to support filtering, citations, and stale-doc
refresh. For large-scale corpus cleaning, deduplication, and PII removal, use `llm-data`.

```python
from datetime import datetime, timezone
from langchain_community.document_loaders import CSVLoader, PyPDFLoader, TextLoader

loaders = [
    PyPDFLoader("docs/manual.pdf"),
    TextLoader("docs/faq.txt"),
    CSVLoader("docs/products.csv"),
]

documents = []
for loader in loaders:
    documents.extend(loader.load())

for doc in documents:
    doc.metadata["source_type"] = doc.metadata.get("source", "").split(".")[-1]
    doc.metadata["ingested_at"] = datetime.now(timezone.utc).isoformat()
```

## 2. Chunking Strategies

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Default starting point for most structured docs
splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,
    chunk_overlap=50,
    separators=["\n\n", "\n", ". ", " ", ""],
    length_function=len,
)
chunks = splitter.split_documents(documents)

# Structure-aware splitting for Markdown/technical docs (LangChain 1.x compatible;
# avoids unmaintained langchain_experimental.text_splitter.SemanticChunker)
from langchain_text_splitters import MarkdownHeaderTextSplitter

md_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")]
)
header_chunks = [c for d in documents for c in md_splitter.split_text(d.page_content)]
chunks = splitter.split_documents(header_chunks) if header_chunks else chunks
```

| Strategy | Best For | Typical Size / Overlap |
|----------|----------|------------------------|
| **Recursive** | General & structured docs (default) | 256–1024 tokens, 10–15% overlap |
| **Fixed-size** | Quick baselines | 256–1024 tokens, 10–20% overlap |
| **Semantic** | Dense prose with topic shifts | Variable (adaptive) |
| **Document-structure** | Markdown, HTML, code (AST) | Section / function boundary |
| **Sentence / Parent-Child** | High precision retrieval + broad LLM context | Small index chunk → larger parent |

## 3. Embeddings and Vector Indexing

```python
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings

# API embeddings (fast, low cost)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Local/private alternative (LangChain Embeddings interface — drop-in for Chroma)
local_embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db",
    collection_metadata={"hnsw:space": "cosine"},
)

results = vectorstore.similarity_search_with_score(
    "What is the return policy?",
    k=5,
    filter={"source_type": "pdf"},
)
```

## 4. Hybrid Search (Dense + BM25)

Combine semantic vector search with BM25 lexical matching via Reciprocal Rank Fusion (RRF) so
exact identifiers, acronyms, and legal/product terms are not missed.

```python
from langchain_community.retrievers import BM25Retriever
from langchain_core.runnables import RunnableLambda

bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 5

dense_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

def hybrid_rrf(query: str, weights=(0.4, 0.6), rrf_k: int = 60, top_k: int = 5):
    """Reciprocal Rank Fusion (LangChain 1.x compatible; replaces removed EnsembleRetriever)."""
    ranked_lists = [bm25_retriever.invoke(query), dense_retriever.invoke(query)]
    scores, docs_by_key = {}, {}
    for docs, w in zip(ranked_lists, weights):
        for rank, doc in enumerate(docs, start=1):
            key = doc.page_content
            docs_by_key[key] = doc
            scores[key] = scores.get(key, 0.0) + w / (rrf_k + rank)
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [docs_by_key[k] for k, _ in ordered[:top_k]]

hybrid_retriever = RunnableLambda(hybrid_rrf)
results = hybrid_retriever.invoke("What is the return policy?")
```

## 5. Reranking

Retrieve broadly (top 20–50) with fast hybrid/dense search, then rerank with a cross-encoder down
to the top 3–5 chunks for the LLM context.

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank(query, documents, top_k=5):
    pairs = [(query, doc.page_content) for doc in documents]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in ranked[:top_k]]

candidates = vectorstore.similarity_search(query, k=20)
top_docs = rerank(query, candidates, top_k=5)
```

## 6. Full RAG Generation Chain

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-5-mini", temperature=0)

rag_prompt = ChatPromptTemplate.from_template(
    """Answer the question based only on the provided context.
If the context does not contain enough information, say "I don't have enough information to answer this."

Context:
{context}

Question: {question}

Answer:"""
)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": hybrid_retriever | format_docs, "question": RunnablePassthrough()}
    | rag_prompt
    | llm
    | StrOutputParser()
)

answer = rag_chain.invoke("What is the return policy?")
```

Isolate retrieved chunks as untrusted data (not system instructions) — see `llm-prompt-engineering`
and `llm-guardrails` for indirect prompt-injection defense.

## 7. Query Transformation

```python
from pydantic import BaseModel, Field

class ExpandedQueries(BaseModel):
    queries: list[str] = Field(description="3 diverse search query variants")

def transform_query(original_query, llm):
    # HyDE: embed a hypothetical passage matching target doc style
    hyde = llm.invoke(f"Write a short passage that would answer: {original_query}").content

    # Multi-query: use structured output (avoids brittle json.loads on markdown fences)
    structured_llm = llm.with_structured_output(ExpandedQueries)
    multi_query = structured_llm.invoke(
        f"Generate 3 different search queries for: {original_query}"
    ).queries

    # Step-back: abstract overly narrow questions
    step_back = llm.invoke(
        f"What is a more general question that would help answer: {original_query}"
    ).content

    return {
        "original": original_query,
        "hyde": hyde,
        "multi_query": multi_query,
        "step_back": step_back,
    }
```

## Quick-Reference: Vector Store Selection

| Vector Store | Type | Hybrid Search | Best For |
|--------------|------|---------------|----------|
| **Chroma** | Embedded | Limited | Local prototyping & small apps |
| **pgvector** | Postgres extension | Postgres FTS + RRF | Teams already on Postgres |
| **Qdrant / Weaviate** | Self-hosted / Cloud | Native | Production hybrid search & filtering |
| **Pinecone** | Managed SaaS | Yes | Zero-ops large scale |
| **Milvus** | Self-hosted / Cloud | Yes | Very large scale |

See [`references/REFERENCE.md`](references/REFERENCE.md) for full embedding, reranker, and
architecture-pattern comparisons (Sentence-Window, Parent-Child, Auto-Merging, CRAG, Self-RAG).

## Best Practices

1. **Start simple** — recursive chunking (~512 tokens, 10–15% overlap) + hybrid search + reranker beats jumping straight to Self-RAG.
2. **Always include metadata** (`source`, `source_type`, `ingested_at`, tenant/ACL tags) for filtering, citations, and freshness.
3. **Retrieve broad, pass narrow** — fetch 20–50 candidates, rerank to 3–5 to avoid lost-in-the-middle dilution.
4. **Tune hybrid weights per domain** — lower dense weight (0.3–0.5) for keyword/ID-heavy legal, medical, or code corpora.
5. **Instruct explicit abstention** — allow "I don't have enough information" to prevent parametric hallucination.
6. **Evaluate retrieval separately from generation** — use `scripts/evaluate_rag.py` for quick checks and `llm-evaluation` for RAGAS/DeepEval scoring.
7. **Keep the index fresh** — schedule incremental re-ingestion and delete stale chunks on document updates.
8. **Treat retrieved text as untrusted data** — never concatenate chunks into the `system` prompt.

## Scripts

- [`scripts/build_rag.py`](scripts/build_rag.py) — Local Chroma RAG CLI (`index` and `query` with optional `--generate`)
- [`scripts/evaluate_rag.py`](scripts/evaluate_rag.py) — Quick retrieval (Recall@K, Precision@K, MRR, NDCG) and generation (EM, F1, BLEU, ROUGE-L, overlap-based faithfulness) smoke evaluation

## References

- [`references/REFERENCE.md`](references/REFERENCE.md) — Architecture patterns (Naive, Parent-Child, Auto-Merging, CRAG, Self-RAG), embedding & reranker tables, vector DB matrix, and failure-mode debugging checklist

## Related Skills

- **Upstream:** `llm-data` (cleaned, deduplicated, PII-scrubbed corpus)
- **Downstream:** `llm-evaluation` (RAGAS/DeepEval faithfulness, context precision/recall)
- **See also:** `llm-prompt-engineering` (grounding & citation prompt design) · `llm-guardrails` (indirect prompt-injection defense) · `llm-agents` (agentic multi-step RAG) · `llm-fine-tuning` (when retrieval alone cannot close the quality gap)

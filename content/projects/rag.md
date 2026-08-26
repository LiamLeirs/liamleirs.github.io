---
title: "Research Paper RAG"
date: 2026-08-26
draft: false
description: "An end-to-end Retrieval-Augmented Generation system for asking grounded questions across research papers using dense retrieval, reranking, local LLM inference, and citation-aware evaluation."
tags:
  - Retrieval-Augmented Generation
  - NLP
  - LLM
  - FAISS
  - Sentence Transformers
  - Qwen
  - Streamlit
---

## Overview

The **Research Paper RAG** project is an end-to-end Retrieval-Augmented Generation system for asking questions across a collection of research papers.

Rather than relying on a ready-made RAG framework, I implemented the main components myself: PDF parsing, paragraph-aware chunking, dense embeddings, FAISS indexing, retrieval, cross-encoder reranking, prompt construction, local language-model generation, citations, and evaluation.

The final system uses **E5-base-v2** for semantic retrieval, **FAISS** for vector search, a **cross-encoder reranker** for more precise candidate ordering, and a locally running **Qwen2.5-3B-Instruct** model for grounded answer generation.

The project was designed as a practical exploration of how the individual components of a RAG system interact, how they can be evaluated separately, and where failures can occur even when the final answer appears plausible.

---

## Project Pipeline

The complete workflow consists of:

```text
Research papers
        ↓
PDF parsing
        ↓
Paragraph-aware chunking
        ↓
Passage embeddings
        ↓
FAISS vector index
        ↓
Dense retrieval
        ↓
Cross-encoder reranking
        ↓
Prompt construction
        ↓
Local Qwen generation
        ↓
Grounded answer + citations
        ↓
Retrieval and generation evaluation
        ↓
Streamlit application
```

This made the project particularly useful for practicing **NLP engineering, vector search, local LLM inference, evaluation design, and application development**.

---

## Document Processing

Research papers are first parsed from PDF into a structured JSON representation containing document metadata and page-level text.

The chunking pipeline was designed to preserve as much semantic structure as possible rather than splitting text at arbitrary character boundaries.

The chunker:

- identifies paragraph-like text blocks
- merges paragraph fragments that continue across page boundaries
- splits oversized blocks at sentence boundaries
- uses word-level splitting only as a final fallback
- creates overlapping chunks while preserving whole blocks where possible
- keeps document and page metadata attached to every chunk

The final configuration uses chunks of up to **500 words** with an **80-word overlap**.

Each generated chunk stores information such as:

- chunk identifier
- document identifier
- document title
- page range
- text
- word count

This metadata is later used both for retrieval and for displaying source citations in generated answers.

---

## Dense Retrieval

The retrieval pipeline uses **`intfloat/e5-base-v2`** to represent document chunks and user questions in a shared embedding space.

Because E5 is trained for asymmetric retrieval, documents and queries are encoded differently:

```text
passage: <research paper chunk>
```

and:

```text
query: <user question>
```

The resulting embeddings are normalized and stored in a **FAISS inner-product index**.

Because the vectors are normalized, inner-product search is equivalent to cosine similarity.

The FAISS index stores only vectors. A separate mapping connects every vector position back to its corresponding chunk identifier, which is then used to recover the original text and metadata.

---

## Reranking

Dense retrieval is efficient, but embedding similarity alone does not always rank the most useful passage highest.

The system therefore uses a second retrieval stage based on a **cross-encoder reranker**.

The initial retriever first returns a larger candidate set. The reranker then evaluates the query together with each retrieved passage and produces a more precise relevance score.

The retrieval flow is therefore:

```text
Question
    ↓
E5 query embedding
    ↓
FAISS retrieval
    ↓
Top candidate passages
    ↓
Cross-encoder reranking
    ↓
Top context passages
```

This two-stage design combines the speed of vector search with the stronger query-document interaction of a cross-encoder.

---

## Local Generation

The highest-ranked passages are passed to a prompt builder together with the user's question.

Each source receives a numeric source identifier and includes its title and page range:

```text
[1] Paper title, pages 4-5
<retrieved passage>

[2] Paper title, page 12
<retrieved passage>
```

The generator is instructed to:

- answer using only the provided sources
- avoid unsupported external knowledge
- cite factual claims using the supplied source identifiers
- use only valid citation identifiers
- state when the provided evidence is insufficient

Generation is performed locally using **Qwen2.5-3B-Instruct**.

The model runs in **4-bit quantized form**, reducing memory usage and making local inference practical on consumer hardware.

Keeping generation local was a deliberate design choice because it allowed the complete RAG pipeline to run without depending on an external LLM API.

---

## Retrieval Evaluation

Retrieval was evaluated using a manually defined set of relevant chunks for evaluation questions.

The evaluation uses:

- **Hit Rate@k** — whether at least one relevant passage appears in the top-k
- **Recall@k** — the proportion of relevant passages retrieved
- **Precision@k** — the proportion of returned passages that are relevant
- **MRR** — the reciprocal rank of the first relevant passage, averaged across questions

The reranked retrieval configuration achieved:

| Metric      |    Result |
| ----------- | --------: |
| Hit@1       | **0.333** |
| Recall@1    | **0.267** |
| Precision@1 | **0.333** |
| Hit@3       | **0.400** |
| Recall@3    | **0.333** |
| Precision@3 | **0.133** |
| Hit@5       | **0.533** |
| Recall@5    | **0.467** |
| Precision@5 | **0.120** |
| MRR         | **0.393** |

These results show that relevant information is often recovered within the candidate set, although ranking the correct passage near the very top remains one of the main challenges.

The evaluation also made clear why retrieval should be evaluated separately from the final generated answer: a plausible response can hide retrieval failures.

---

## Generation Evaluation

The complete RAG pipeline was evaluated on **30 questions** with reference answers.

The generation evaluation measures several different aspects of answer quality:

| Metric                |    Result |
| --------------------- | --------: |
| Semantic Similarity   | **0.908** |
| Citation Presence     | **0.933** |
| Citation Validity     | **0.933** |
| Citation Faithfulness | **0.334** |

### Semantic similarity

Generated answers and reference answers are embedded and compared using cosine similarity.

The average semantic similarity of approximately **0.91** indicates that the generated answers generally remain close to the expected subject and meaning.

However, semantic similarity alone is not sufficient to determine factual correctness. During development, several answers remained semantically close to the reference while still missing or replacing an important detail.

### Citation presence and validity

Citation presence measures whether an answer contains citations at all.

Citation validity checks whether generated citations refer to source identifiers that were actually supplied to the generator.

Both reached approximately **93%**, meaning the model usually followed the citation format and usually referenced valid sources.

### Citation faithfulness

Citation faithfulness attempts to measure whether the cited evidence actually supports the associated claim.

For this metric, generated claims are compared with sentences from the cited source using a **Natural Language Inference cross-encoder**.

This score is considerably lower than the other generation metrics.

Part of this reflects genuine grounding failures, but the metric also has limitations of its own. Evidence can be distributed across multiple sentences, and NLI models can underestimate support when a generated claim paraphrases information differently from the source.

For that reason, citation faithfulness should be interpreted as a diagnostic metric rather than absolute ground truth.

---

## Evaluation Insights

One of the most useful parts of the project was discovering that apparently strong aggregate metrics can hide different types of failure.

For example:

- a retrieved passage may be semantically similar but not contain the exact information needed
- the generator may answer a related question rather than the requested one
- a citation identifier may be valid while the cited passage does not actually support the claim
- semantic similarity can remain high even when an important detail is missing
- retrieval and generation errors can produce similar-looking final failures

This reinforced the importance of evaluating a RAG system at multiple levels instead of reporting only final answer quality.

---

## Interactive Application

The complete pipeline is exposed through a **Streamlit application**.

Users can ask questions about the indexed research papers and inspect the evidence used to produce each answer.

The application provides:

- conversational question answering
- generated answers with inline citations
- expandable retrieved passages
- paper titles and page ranges
- configurable retrieval candidate count
- configurable number of passages passed to the generator
- persistent conversation history during a session

The full RAG pipeline is cached as a Streamlit resource so that the embedding model, reranker, FAISS index, and generator remain loaded between questions.

![Research Paper RAG Streamlit Application](/projects/rag/app.png)

---

## Limitations

The largest limitations of the current project are related to **retrieval quality, generation capacity, and evaluation scale**.

In particular:

- the evaluation dataset contains only 30 generation questions
- relevance labels and reference answers are specific to the current research-paper collection
- dense retrieval can return highly related passages that do not contain the exact required fact
- cross-encoder reranking adds additional inference cost
- the local 3B generator is less capable than much larger language models
- citation formatting is not completely reliable
- NLI-based citation faithfulness is itself an imperfect evaluation method
- the indexed document collection is currently static
- retrieval is dense-only rather than hybrid lexical and semantic search

The system should therefore be viewed as a research and engineering project rather than a production-grade academic assistant.

---

## What I Would Improve Next

The most valuable next improvements would focus on retrieval quality and more robust grounding.

In particular, I would investigate:

- hybrid **BM25 + dense retrieval**
- stronger reranking models
- query rewriting or expansion for difficult questions
- improved claim-to-source citation alignment
- larger local generators when hardware allows
- automatic document upload and indexing through the interface
- larger and more diverse evaluation sets
- improved claim-level faithfulness evaluation
- dynamic knowledge-base updates

Given the evaluation results, improving retrieval and grounding is likely to provide more value than simply increasing generation length or prompt complexity.

---

## What I Learned

This project was useful because it required working with the full RAG pipeline rather than treating retrieval or generation as a black box.

It involved:

- parsing and cleaning real research-paper PDFs
- designing paragraph-aware chunking rather than using fixed text slices
- understanding asymmetric query and passage embeddings
- building and querying a FAISS vector index
- maintaining mappings between vectors and document metadata
- comparing dense retrieval with cross-encoder reranking
- running a quantized language model locally
- designing prompts for grounded generation and citations
- separating retrieval evaluation from generation evaluation
- implementing retrieval metrics such as Hit@k, Recall@k, Precision@k, and MRR
- experimenting with semantic and NLI-based generation metrics
- discovering limitations in automatic RAG evaluation itself
- exposing the final pipeline through an interactive application

The main lesson was that building a useful RAG system involves considerably more than connecting a vector database to a language model.

**Chunking strategy, retrieval quality, reranking, prompt design, citation behavior, and evaluation methodology all influence the final result.**

---

## Technologies

`Python` · `PyMuPDF` · `Sentence Transformers` · `E5` · `FAISS` · `Cross-Encoders` · `Hugging Face Transformers` · `Qwen2.5` · `PyTorch` · `BitsAndBytes` · `SciPy` · `Streamlit`

---

## Links

- [View the source code on GitHub](https://github.com/LiamLeirs/research-paper-rag)

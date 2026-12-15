# RAG System Evaluation: BM25 vs Semantic Retrieval

## Overview

This project develops and evaluates a small Retrieval-Augmented Generation (RAG) system using a fictional company's internal policy documents.

The objective is to compare lexical and semantic retrieval approaches, evaluate generated answers, investigate refusal behavior, and identify opportunities for improving retrieval quality.

The project focuses on practical evaluation rather than simply building a chatbot.

## Objectives

- Implement BM25 lexical retrieval.
- Implement semantic retrieval using Sentence Transformers.
- Compare retrieval performance using standard ranking metrics.
- Generate context-grounded answers using an LLM.
- Evaluate answer completeness and refusal behavior.
- Perform error analysis and develop improvement recommendations.

## Technology Stack

- Python
- Pandas and NumPy
- Jupyter Notebook
- Sentence Transformers
- Rank-BM25
- Scikit-learn
- Matplotlib
- OpenAI-compatible API through OpenRouter

## Dataset

The knowledge base contains 10 synthetic company policy documents covering:

- Employee benefits
- Business expenses and travel
- Leave and remote work
- IT support and security
- Meetings and data handling

Two evaluation datasets were developed:

| Dataset | Questions | Answerable |
|---|---:|---:|
| Baseline | 40 | 36 |
| Challenge | 20 | 15 |
| **Total** | **60** | **51** |

The datasets also contain unanswerable questions to test whether the system appropriately refuses unsupported requests.

## Methodology

### 1. Data Preparation

Loaded and inspected the policy documents and evaluation questions. Checked missing values, duplicate questions, document identifiers, and dataset consistency.

### 2. BM25 Retrieval

Implemented keyword-based retrieval using the Rank-BM25 library.

### 3. Semantic Retrieval

Generated document and query embeddings using the `all-MiniLM-L6-v2` Sentence Transformer model. Used cosine similarity to rank relevant documents.

### 4. Retrieval Evaluation

Compared both retrieval approaches using:

- Precision@K
- Recall@K
- Mean Reciprocal Rank (MRR)

### 5. RAG Answer Generation

Retrieved relevant documents and supplied them as context to an LLM through OpenRouter.

The generation prompt instructed the model to answer exclusively from the supplied documents and refuse unsupported questions.

### 6. Answer Evaluation and Error Analysis

Evaluated generated answers using manually defined completeness criteria and refusal checks. Investigated retrieval coverage and identified potential weaknesses.

## Results

### Retrieval Comparison — Challenge Dataset

| Metric | BM25 | Semantic |
|---|---:|---:|
| Precision@1 | 0.733 | 1.000 |
| Precision@3 | 0.289 | 0.333 |
| Recall@1 | 0.733 | 1.000 |
| Recall@3 | 0.867 | 1.000 |
| Recall@5 | 0.933 | 1.000 |
| MRR | 0.817 | 1.000 |

Semantic retrieval outperformed BM25 across all reported ranking metrics on the challenge dataset.

### RAG Answer Evaluation

| Metric | Result |
|---|---:|
| Average answer completeness | 1.000 |
| Correct refusal accuracy | 1.000 |
| Retrieval coverage (Top 3) | 1.000 |

The system retrieved the relevant document within the top three results for all 15 answerable challenge questions and correctly refused all five unanswerable questions.

## Key Findings

- Both retrieval approaches performed perfectly on the baseline dataset.
- Semantic retrieval maintained perfect MRR on the more challenging dataset.
- BM25 was more affected by variations in question wording.
- The system correctly refused unsupported questions in the challenge evaluation.
- Combining lexical and semantic retrieval could be a promising direction for further experimentation.

## Limitations

- The knowledge base consists of only 10 synthetic documents.
- The evaluation datasets are relatively small and manually constructed.
- Completeness is based on manually defined keyword criteria.
- Refusal accuracy is measured on only five unanswerable challenge questions.
- Results should not be interpreted as evidence of general performance on production RAG systems.

## Future Improvements

- Experiment with hybrid retrieval.
- Introduce a reranking component.
- Expand the evaluation dataset.
- Develop more comprehensive faithfulness and factual-correctness evaluation.
- Measure response latency and API usage.
- Compare alternative embedding models.

## Project Structure

```text
tensorops_rag_evaluation/
│
├── data/
│   ├── documents/
│   ├── evaluation_questions.csv
│   └── challenge_questions.csv
│
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_bm25_retrieval.ipynb
│   ├── 03_bm25_evaluation.ipynb
│   ├── 04_semantic_retrieval.ipynb
│   ├── 05_retrieval_comparison.ipynb
│   ├── 06_challenge_evaluation.ipynb
│   ├── 07_rag_answer_generation.ipynb
│   ├── 08_rag_answer_evaluation.ipynb
│   ├── 09_error_analysis.ipynb
│   └── 10_final_results.ipynb
│
├── results/
├── .gitignore
├── requirements.txt
└── README.md
```

## Reproducibility

1. Clone the repository.
2. Install the dependencies listed in `requirements.txt`.
3. Configure an OpenRouter API key in a local `.env` file to run answer generation.
4. Execute the notebooks in numerical order.

Retrieval and most evaluation steps run locally. Answer generation requires an API connection.

**Note:** The API key must never be committed to the repository.
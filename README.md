# ResearchLens AI

Evidence-based document question answering with local LLM inference, comparative retrieval and source inspection. A research/portfolio prototype, not a validated factuality system.

**PyTorch · Transformers · MiniLM · FAISS · BM25 · Reciprocal Rank Fusion · Cross-encoder · Qwen2.5-3B · Streamlit**

## Results

Four research papers, 72 PDF pages and 433 page-preserving chunks. Retrieval evaluation uses relevant **document** labels, not passage-level annotations.

| Retrieval | Hit@5 | MRR@5 | Document coverage@5 | Mean latency |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 1.0000 | 0.9524 | 0.9643 | 1.8 ms |
| Dense | 1.0000 | 1.0000 | 0.9286 | 11.3 ms |
| Hybrid | 1.0000 | 1.0000 | 0.9643 | 8.8 ms |
| Rerank | 1.0000 | 1.0000 | 0.9286 | 78.9 ms |

![Document retrieval benchmark](results/retrieval_comparison.png)

Hybrid retrieval tied for highest coverage and achieved perfect first-relevant-document rank on this small benchmark. Reranking took about 9 times as long as hybrid without improving these document-level metrics. Passage-level relevance and answer quality may differ. Timings are from the original Colab run, not universal performance guarantees.

| Generation run | Valid citation indices (answerable) | Correct abstentions (unanswerable) | Incorrect abstentions |
| --- | ---: | ---: | ---: |
| V1: Qwen 1.5B, rerank, 5 passages | 0/5 | 3/3 | 1/5 |
| V2: Qwen 1.5B, hybrid, 8 passages, revised prompt | 1/5 | 2/3 | 0/5 |
| V3: Qwen 3B, same V2 settings | 4/5 | 3/3 | 1/5 |
| Fresh questions, frozen V3 | 4/6 | 3/3 | 2/6 |

These are the original notebook's citation-index and exact-abstention scores. Its citation parser does not fully handle grouped references. Valid indices do not establish that the cited text entails an answer. The live application recognizes individual and grouped source references. Development questions were reused across V1–V3; the final nine questions are fresh, but small and from the same corpus. Manual review identified incomplete explanations and failures on cross-document questions. In the final run, four answered questions were broadly conceptually correct, though some cited passages supported only part of the answer; the other two answerable questions received abstentions. This is a qualitative review, not an independently labeled factuality score.

## Architecture

```mermaid
flowchart TD
    A[PDFs] --> B[Page-preserving text chunks]
    B --> C[MiniLM embeddings and FAISS]
    B --> D[BM25]
    C --> E[Reciprocal rank fusion]
    D --> E
    E --> F[Optional cross-encoder reranking]
    E --> G[Final Qwen 3B generation]
    G --> H[Answer and inspectable source passages]
```

- Chunks: 130 words, 30-word overlap, single-page metadata.
- Dense search: normalized 384-dimensional MiniLM embeddings, FAISS inner product.
- Hybrid: reciprocal rank fusion (constant 60); optional cross-encoder candidate reranking.
- Final generator: Qwen2.5-3B-Instruct, 8 hybrid passages, deterministic decoding, maximum 320 new tokens, evidence-only prompt with explicit abstention instructions. No fine-tuning or API calls for generation.

## Run the application

Python in an isolated environment is recommended. A GPU is strongly preferred for generation. CPU retrieval is practical, but the unquantized 3B model requires substantial RAM (FP32 weights alone approximately 12 GB) and may generate slowly. Initial model downloads require internet and several GB of disk space. No API key is needed. Check model-specific license terms before redistribution or commercial use.

Windows PowerShell, from the extracted project directory:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On Linux/macOS use `python3 -m venv .venv` and `.venv/bin/python` instead. Open the experimental results tab without downloading models. Build the document index in the sidebar to enable retrieval and answer generation. Select the four-paper demo corpus or upload your own text-based PDFs. The live assistant uses the V3 configuration; the retrieval explorer allows comparison of all four methods. The notebook includes the original baseline demo cell as well as all V2/V3 and fresh-question experiments; use `answer_v2(question)` after loading the 3B model to reproduce the final configuration.

## Reproducibility and limitations

Run `ResearchLens_AI.ipynb` in Colab with a GPU. The notebook contains the actual experiment code with outputs cleared; exported metric tables are preserved. PDFs and model weights are downloaded from original hosts at runtime, not bundled. The local dashboard archive retains complete exported answer reviews for private inspection. The lightweight repository keeps the numerical metrics and per-question flags but excludes full extracted paper passages and generated answer transcripts to avoid unnecessary redistribution of third-party text. Source URLs and PDF page numbers are available at runtime. The original arXiv URLs are not version-pinned, so future revisions may affect page numbers and extraction. Model and library versions may affect results.

Known limitations: small corpus, document-level retrieval labels, small manually designed evaluation sets, imperfect citations and abstention, no OCR, potential PDF reading-order issues, no claim of resistance to prompt injection, no independent factuality benchmark, and no production deployment. Dashboard source syntax, PDF chunking and citation parsing passed implementation checks. The Streamlit dashboard was subsequently launched on Windows, and the four-paper collection was successfully indexed on CPU (433 chunks). Local retrieval-query verification and live dashboard generation remain unverified. The unquantized generator was not run on the 16 GB laptop due to limited available RAM. Original notebook experiments, including generation, ran successfully in Colab on a Tesla T4.

Implementation and packaging were AI-assisted; experiments were executed in Colab by Omar Sawalha. 

## Sources

- He et al., [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385).
- Selvaraju et al., [Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization](https://arxiv.org/abs/1610.02391).
- Roth et al., [Towards Total Recall in Industrial Anomaly Detection](https://arxiv.org/abs/2106.08265).
- Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401).
- [Qwen2.5-3B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct).
- [MiniLM embedding model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2).

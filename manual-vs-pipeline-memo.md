# Manual QA vs Pipeline Comparison Memo (Challenge Tier 3)

## Objective
Re-implemented the extractive QA pipeline manually using `AutoModelForQuestionAnswering` + `AutoTokenizer`, extracting start/end logits, applying span constraints, and converting token indices back to character spans.

## Results (on 30-example subset)

| Implementation     | Exact Match (EM) | Token F1   | Notes |
|--------------------|------------------|------------|-------|
| Hugging Face Pipeline | **0.4667**      | **0.6413** | Production-ready |
| Manual Implementation | 0.2667          | 0.4179     | Basic version |

## Analysis of Divergences
The manual implementation performed noticeably worse than the official pipeline. Main reasons:

- The pipeline includes additional post-processing logic (better answer validation, score normalization, handling of impossible answers, etc.).
- Manual version uses simple `argmax` on start/end logits without advanced constraints (e.g., `max_answer_length`, `min_score_diff`).
- Token-to-character offset mapping and special token handling can be tricky and error-prone.

## Key Learnings
- The Hugging Face pipeline is highly optimized and includes many subtle improvements that are not obvious from the basic `AutoModel` code.
- Implementing QA from scratch requires deep understanding of:
  - Tokenization and offset mapping
  - Logits → span conversion
  - Edge cases (empty answers, impossible questions, long contexts)

This exercise highlighted why most production systems use the pipeline or fine-tuned higher-level abstractions rather than raw model inference.

## Conclusion
While the manual version works, it is significantly less accurate. For real applications, the official pipeline (or carefully tuned custom logic) is strongly recommended.
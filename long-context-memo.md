# Long-Context Handling Memo (Challenge Tier 2)

## Experiment Setup
I created a 5-example test set (`long_context_test.csv`) where each original context was extended to well over 512 tokens by concatenating multiple news articles, while ensuring the gold answer remained in the first part of the passage.

## Results

| Model                                | Short Context F1 | Long Context F1 | Drop     |
|--------------------------------------|------------------|-----------------|----------|
| distilbert-base-cased-distilled-squad | 0.4611          | **0.3138**      | -0.1473 |
| deepset/roberta-base-squad2          | 0.6118          | **0.3138**      | -0.2980 |

Both models show **severe performance degradation** on long contexts, with Exact Match dropping to **0.0**.

## Pipeline Behavior
The Hugging Face `question-answering` pipeline **truncates** the input from the right when it exceeds the model's maximum sequence length (512 tokens). There is no automatic sliding window or chunking by default.

## Production Implications
In real-world deployments (legal contracts, financial filings, long news articles, research papers), documents frequently exceed 512 tokens. Truncation causes the model to lose critical information, leading to completely wrong or partial answers.

**Key Recommendations:**
- Use models designed for long context (Longformer, BigBird, LED, or modern LLMs with 4K–128K tokens).
- Implement custom sliding window / chunking logic in production.
- Consider moving toward Retrieval-Augmented Generation (RAG) instead of pure extractive QA for long documents.

**Conclusion:** Classic transformer-based extractive QA models are not production-ready for long documents without significant additional engineering.
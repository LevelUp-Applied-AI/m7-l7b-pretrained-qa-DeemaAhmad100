# Pre-trained QA Evaluation Report

## 1. Dataset Description
This dataset contains 1,000 extractive QA examples curated from CNN tech and entertainment news articles. Each instance includes a question, a news context passage, and a gold answer that is a literal substring of the context.

## 2. Model
**Model**: `distilbert-base-cased-distilled-squad`  
Hugging Face Hub: [https://huggingface.co/distilbert-base-cased-distilled-squad](https://huggingface.co/distilbert-base-cased-distilled-squad)

## 3. Aggregate Metrics
- **Exact Match (EM)**: 0.34  
- **Token F1**: 0.46  

The gap between EM and F1 indicates that the model often captures partial semantic overlap but struggles with precise span boundaries.

## 4. Failure-mode Taxonomy

**Failure Mode 1: Distractor Entity**  
The model selects a different plausible named entity present in the context.  
**Example** (NEWS_0221_Q5):  
- Question: Who is fast-tracking to get married?  
- Gold: Jade Goody  
- Predicted: Tweed

**Failure Mode 2: Overly Broad Answer**  
The model returns a long or general phrase instead of the concise gold span.  
**Example** (NEWS_0593_Q2):  
- Question: What is the film about?  
- Gold: Michael Oher, who went from being a homeless...  
- Predicted: The Blind Side

**Failure Mode 3: Partial Span / Boundary Error**  
The model extracts only part of the correct answer or misses boundary words.  
**Example** (NEWS_0521_Q3):  
- Question: What year is the Bureau of Labor Statistics report?  
- Gold: (May 2008)  
- Predicted: 2008

## Model Comparison (Challenge Tier 1)

| Model                              | Exact Match (EM) | Token F1 | Notes                     |
|------------------------------------|------------------|----------|---------------------------|
| distilbert-base-cased-distilled-squad | 0.34            | 0.46    | Faster, smaller           |
| deepset/roberta-base-squad2        | **0.47**        | **0.61**| Better precision          |

RoBERTa-base-squad2 clearly outperforms DistilBERT on both metrics. It is stronger at span precision and more resistant to distractor entities. However, it is slower and larger in size. DistilBERT remains useful when speed or limited resources are the priority.

## 5. Domain Judgment
I would **not ship** this model (even RoBERTa) as-is for **medical literature** or **legal contracts**. With EM scores below 0.50, the risk of distractor entities and boundary errors is too high in domains where faithfulness and precision are critical. It could be used in **tech customer documentation** as a first-pass assistant with human review, but improved no-answer detection and long-context handling would be required for production use.
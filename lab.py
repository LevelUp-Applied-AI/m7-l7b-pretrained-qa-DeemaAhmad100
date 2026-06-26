"""
Module 7 Week B — Applied Lab: Pre-Trained QA Evaluation + Challenge Tier 1
"""

import json
import os
import re
import string

import pandas as pd
from transformers import pipeline


# -- Helpers (provided) ------------------------------------------------------

def get_data_path() -> str:
    return os.environ.get("DATA_PATH", "data/tech_news_qa.csv")


def get_qa_model_name() -> str:
    return "distilbert-base-cased-distilled-squad"


def load_examples(data_path: str) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    required = {"qid", "question", "context", "gold_answer"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{data_path} is missing required columns: {missing}")
    return df


# -- Normalization & Metrics -------------------------------------------------

def normalize_answer(s: str) -> str:
    if not s:
        return ""
    s = s.lower()
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    s = s.translate(str.maketrans('', '', string.punctuation))
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def exact_match(pred: str, gold: str) -> int:
    return int(normalize_answer(pred) == normalize_answer(gold))


def token_f1(pred: str, gold: str) -> float:
    pred = normalize_answer(pred)
    gold = normalize_answer(gold)

    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0

    pred_tokens = pred.split()
    gold_tokens = gold.split()
    common = sum(min(pred_tokens.count(t), gold_tokens.count(t)) for t in set(pred_tokens) & set(gold_tokens))

    if common == 0:
        return 0.0

    precision = common / len(pred_tokens)
    recall = common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


# -- Pipeline Functions ------------------------------------------------------

def build_qa_pipeline(model_name: str):
    return pipeline("question-answering", model=model_name)


def predict_one(qa, question: str, context: str) -> str:
    try:
        result = qa(question=question, context=context)
        return result["answer"]
    except Exception:
        return ""


def evaluate_qa(qa, examples: pd.DataFrame) -> dict:
    predictions = []
    em_scores = []
    f1_scores = []

    for _, row in examples.iterrows():
        qid = str(row["qid"])
        question = row["question"]
        context = row["context"]
        gold = row["gold_answer"]

        pred = predict_one(qa, question, context)
        em = exact_match(pred, gold)
        f1 = token_f1(pred, gold)

        context_excerpt = (context[:80] + "...") if len(context) > 80 else context

        predictions.append({
            "qid": qid,
            "question": question,
            "context_excerpt": context_excerpt,
            "gold_answer": gold,
            "predicted_answer": pred,
            "em": em,
            "f1": round(f1, 4)
        })

        em_scores.append(em)
        f1_scores.append(f1)

    return {
        "em": round(sum(em_scores) / len(em_scores), 4),
        "f1": round(sum(f1_scores) / len(f1_scores), 4),
        "n": len(examples),
        "predictions": predictions,
    }


# -- Challenge Tier 1: Second Model ------------------------------------------

def evaluate_second_model(examples):
    """Evaluate RoBERTa model (Challenge Tier 1)"""
    print("\nLoading second model: deepset/roberta-base-squad2 ... (this may take a minute)")
    qa2 = build_qa_pipeline("deepset/roberta-base-squad2")
    result2 = evaluate_qa(qa2, examples)

    # Save artifacts
    pd.DataFrame(result2["predictions"]).to_csv("qa_predictions_roberta.csv", index=False)
    
    metrics2 = {
        "em": result2["em"],
        "f1": result2["f1"],
        "n": result2["n"],
        "model": "deepset/roberta-base-squad2"
    }
    with open("qa_metrics_roberta.json", "w") as f:
        json.dump(metrics2, f, indent=2)

    print(f"RoBERTa → EM = {result2['em']:.4f} | F1 = {result2['f1']:.4f}")
    return metrics2


# -- Main --------------------------------------------------------------------

def main() -> None:
    examples = load_examples(get_data_path())
    
    # Original Model (DistilBERT)
    print("Loading first model: distilbert-base-cased-distilled-squad ...")
    qa = build_qa_pipeline(get_qa_model_name())
    result = evaluate_qa(qa, examples)

    # Save original artifacts
    pd.DataFrame(result["predictions"]).to_csv("qa_predictions.csv", index=False)
    metrics = {
        "em": result["em"], "f1": result["f1"], "n": result["n"],
        "model": get_qa_model_name()
    }
    with open("qa_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"DistilBERT → EM = {result['em']:.4f} | F1 = {result['f1']:.4f}")

    # Challenge Tier 1
    metrics2 = evaluate_second_model(examples)

    print("\n=== Model Comparison ===")
    print(f"DistilBERT : EM = {metrics['em']:.4f} | F1 = {metrics['f1']:.4f}")
    print(f"RoBERTa    : EM = {metrics2['em']:.4f} | F1 = {metrics2['f1']:.4f}")


if __name__ == "__main__":
    main()
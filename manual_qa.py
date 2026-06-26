"""
Challenge Tier 3: Manual QA Inference Loop
Compare manual implementation vs Hugging Face pipeline
"""

import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering, pipeline
import pandas as pd
import re
import string
from tqdm import tqdm


# --------------------- Metrics ---------------------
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


# --------------------- Manual QA Class ---------------------
class ManualQA:
    def __init__(self, model_name="distilbert-base-cased-distilled-squad"):
        print(f"Loading {model_name} for manual inference...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        self.model.eval()
        self.max_length = 512

    def predict(self, question: str, context: str) -> str:
        # Tokenize with offset mapping
        inputs = self.tokenizer(
            question,
            context,
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt",
            return_offsets_mapping=True
        )

        offset_mapping = inputs.pop("offset_mapping").squeeze().tolist()

        with torch.no_grad():
            outputs = self.model(**inputs)

        start_logits = outputs.start_logits.squeeze()
        end_logits = outputs.end_logits.squeeze()

        # Get best span
        start_idx = torch.argmax(start_logits)
        end_idx = torch.argmax(end_logits)

        if end_idx < start_idx:
            end_idx = start_idx

        # Convert to character positions
        start_char = offset_mapping[start_idx][0] if start_idx < len(offset_mapping) else 0
        end_char = offset_mapping[end_idx][1] if end_idx < len(offset_mapping) else len(context)

        answer = context[start_char:end_char].strip()
        return answer


# --------------------- Main Comparison ---------------------
def main():
    print("Loading 30 random examples...")
    df = pd.read_csv("data/tech_news_qa.csv")
    sample = df.sample(30, random_state=42).reset_index(drop=True)

    # Manual Model
    manual_qa = ManualQA()

    # Pipeline for comparison
    pipe = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")

    print("\nRunning comparison on 30 examples...\n")
    results = []

    for i, row in tqdm(sample.iterrows(), total=len(sample), desc="Comparing"):
        qid = row["qid"]
        question = row["question"]
        context = row["context"]
        gold = row["gold_answer"]

        # Pipeline prediction
        try:
            pipe_out = pipe(question=question, context=context)
            pipe_pred = pipe_out["answer"]
        except:
            pipe_pred = ""

        # Manual prediction
        manual_pred = manual_qa.predict(question, context)

        em_pipe = exact_match(pipe_pred, gold)
        f1_pipe = token_f1(pipe_pred, gold)
        em_manual = exact_match(manual_pred, gold)
        f1_manual = token_f1(manual_pred, gold)

        results.append({
            "qid": qid,
            "question": question,
            "gold": gold,
            "pipe_pred": pipe_pred,
            "manual_pred": manual_pred,
            "em_pipe": em_pipe,
            "f1_pipe": round(f1_pipe, 4),
            "em_manual": em_manual,
            "f1_manual": round(f1_manual, 4)
        })

    # Summary
    df_results = pd.DataFrame(results)
    df_results.to_csv("manual_vs_pipeline.csv", index=False)

    print("\n=== Final Comparison Results ===")
    print(f"Pipeline  → Avg EM: {df_results['em_pipe'].mean():.4f} | Avg F1: {df_results['f1_pipe'].mean():.4f}")
    print(f"Manual    → Avg EM: {df_results['em_manual'].mean():.4f} | Avg F1: {df_results['f1_manual'].mean():.4f}")


if __name__ == "__main__":
    main()
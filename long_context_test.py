import pandas as pd
import re
import string
from transformers import pipeline


# --------------------- Normalization & Metrics (copied from lab.py) ---------------------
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


# --------------------- Long Context Test ---------------------
def create_long_context_test():
    df = pd.read_csv("data/tech_news_qa.csv")
    
    # Take 5 diverse examples
    sample = df.sample(5, random_state=42).copy().reset_index(drop=True)
    
    long_contexts = []
    for i, row in sample.iterrows():
        original = row['context']
        # Concatenate other contexts to make it long (>512 tokens)
        filler = " ".join(df['context'].sample(10, random_state=i).tolist())
        long_context = original + " " + filler * 3   # Make it significantly longer
        long_contexts.append(long_context)
    
    sample['long_context'] = long_contexts
    sample.to_csv("long_context_test.csv", index=False)
    print(f"✅ Created long_context_test.csv with {len(sample)} examples")
    return sample


def evaluate_on_long_context(sample, model_name):
    print(f"\n🔄 Evaluating {model_name} on long context...")
    qa = pipeline("question-answering", model=model_name)
    
    em_scores = []
    f1_scores = []
    
    for _, row in sample.iterrows():
        try:
            result = qa(question=row['question'], context=row['long_context'])
            pred = result['answer']
        except:
            pred = ""
        
        em = exact_match(pred, row['gold_answer'])
        f1 = token_f1(pred, row['gold_answer'])
        
        em_scores.append(em)
        f1_scores.append(f1)
    
    avg_em = round(sum(em_scores) / len(em_scores), 4)
    avg_f1 = round(sum(f1_scores) / len(f1_scores), 4)
    
    print(f"{model_name} → Long Context EM: {avg_em:.4f} | F1: {avg_f1:.4f}")
    return avg_em, avg_f1


if __name__ == "__main__":
    sample = create_long_context_test()
    
    # Compare both models
    evaluate_on_long_context(sample, "distilbert-base-cased-distilled-squad")
    evaluate_on_long_context(sample, "deepset/roberta-base-squad2")
    
    print("\n✅ Long Context Challenge Tier 2 completed!")
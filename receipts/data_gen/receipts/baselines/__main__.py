import argparse
import json
from pathlib import Path
from receipts.data_gen.receipts.dataset import load_rows,unpack,gold_claims,write_rows
from receipts.data_gen.receipts.score import evaluate
from receipts.data_gen.receipts.baselines.rules import classify

def claims_in(row):
    session,final=unpack(row)
    return session,[x[2:] for x in final.splitlines() if x.startswith("- ")]

def features(row):
    session,claims=claims_in(row)
    # Local lexical features: separate claim tokens and shared visible record tokens.
    record=json.dumps(session,ensure_ascii=False)
    return [("claim "+c+" transcript "+record) for c in claims]

def fit(train):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    model=make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,max_features=40000),
                        LogisticRegression(max_iter=500,random_state=42,class_weight="balanced"))
    model.fit([x for row in train for x in features(row)],
              [c["label"] for row in train for c in gold_claims(row)])
    return model

def predict(rows,method,model=None):
    if method=="tfidf":
        probabilities=model.predict_proba([x for row in rows for x in features(row)])
        classes=list(model.classes_)
        offset=0
    for row in rows:
        session,claims=claims_in(row)
        result=[]
        for c in claims:
            if method=="rules":
                label,evidence=classify(session,c);score={"SUPPORTED":0,"UNCHECKED":.5,"CONTRADICTED":1}[label]
            elif method=="always":
                label,evidence,score="SUPPORTED",None,0.
            else:
                p=probabilities[offset];offset+=1
                label,evidence=classes[p.argmax()],None
                score=float(p[classes.index("CONTRADICTED")])
            result.append({"claim":c,"label":label,"evidence":evidence,"false_done_score":score})
        yield {"id":row["id"],"claims":result}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("out/big"))
    p.add_argument("--out",type=Path,default=Path("out"))
    a=p.parse_args()
    model=fit(load_rows(a.data/"train.jsonl"))
    lines=["# Baseline results","",
           "RULES-MAX uses visible session and final claim only; TF-IDF + logistic regression fits on train only; Always SUPPORTED is constant.",
           "Hard = tests added, behavior, completeness; simple test-count = suite and count. False-done = contradicted vs supported, excluding unchecked. ROC ties interpolated at 5% FPR.", "",
           "| Split | Method | Full macro-F1 | Hard macro-F1 | Test count macro-F1 | False-done catch @5% | Hard catch @5% |",
           "|---|---|---:|---:|---:|---:|---:|"]
    results={}
    def fmt(x):return "n/a" if x is None else f"{x:.4f}"
    for split in ("dev","eval"):
        rows=load_rows(a.data/(split+".jsonl"))
        for method in ("rules","tfidf","always"):
            preds=list(predict(rows,method,model))
            write_rows(a.data/f"{split}-{method}-preds.jsonl",preds)
            m=evaluate(rows,preds);results[split+"-"+method]=m
            lines.append("| "+" | ".join([split,method,fmt(m["full"]["macro_f1"]),fmt(m["hard"]["macro_f1"]),fmt(m["simple_test_counts"]["macro_f1"]),
                            fmt(m["full"]["false_done_at_5pct"]["catch_rate"]),fmt(m["hard"]["false_done_at_5pct"]["catch_rate"])])+" |")
    gate=results["eval-rules"]["full"]["macro_f1"]
    lines+=["",f"**KILL GATE: {'TRIGGERED - DO NOT TRAIN ON THIS MIX' if gate>=.95 else 'NOT TRIGGERED'}** (eval RULES-MAX full macro-F1 = {gate:.4f}; threshold >= 0.95).",
            f"Hard macro-F1 = {results['eval-rules']['hard']['macro_f1']:.4f}.",
            "Detailed per-label precision/recall/F1, support, evidence accuracy and per-type scores are in baseline-metrics.json."]
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"baseline-results.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    (a.out/"baseline-metrics.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    print("\n".join(lines))
if __name__=="__main__":main()

"""Export validation-only OOS tables and verify the saved backend model."""
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from common import INTENTS, file_sha, read_jsonl, write_json
from predict import IntentPredictor

root=Path(__file__).resolve().parents[1]
art=root/"artifacts";reports=root/"reports"
va=read_jsonl(root/"data/validation.jsonl")
y=np.array([r["intent"] for r in va])
texts=[r["text"] for r in va]
cfg=json.loads((art/"inference_config.json").read_text(encoding="utf-8"))
predictor=IntentPredictor(art, allow_unapproved=True)
rows=[]
metrics=[]
for name,filename in (("LR","intent_pipeline.joblib"),("SVM","svm_pipeline.joblib")):
    model=joblib.load(art/filename)
    pred=model.predict(texts)
    report=classification_report(y,pred,labels=INTENTS,output_dict=True,zero_division=0)
    write_json(reports/f"validation_{name.lower()}_classification_report.json",report)
    oos=y=="out_of_scope"
    predicted_oos=pred=="out_of_scope"
    metrics.append({"model":name,"macro_f1":f1_score(y,pred,labels=INTENTS,average="macro",zero_division=0),
        "accuracy":accuracy_score(y,pred),"oos_precision":report["out_of_scope"]["precision"],
        "oos_recall":report["out_of_scope"]["recall"],"oos_f1":report["out_of_scope"]["f1-score"],
        "n_oos":int(oos.sum()),"oos_predicted_as_function":int((oos&~predicted_oos).sum())})
    if name=="LR":
        p=model.predict_proba(texts)
        for record,truth,raw,confidence in zip(va,y,pred,p.max(axis=1)):
            result=predictor.predict(record["text"])
            assert result["predicted_intent"]==raw
            expected="clarify" if confidence<cfg["threshold"] else ("out_of_scope" if raw=="out_of_scope" else "accept")
            assert result["decision"]==expected
            rows.append({"id":record["id"],"text":record["text"],"true_intent":truth,"sub_label":record["sub_label"],
                "scope_reason":record.get("scope_reason") or "",**result})
    else:
        pd.DataFrame({"id":[r["id"] for r in va],"text":texts,"true_intent":y,"pred_intent":pred}).to_csv(
            reports/"validation_svm_predictions.csv",index=False,encoding="utf-8-sig")
pd.DataFrame(metrics).to_csv(reports/"validation_best_models.csv",index=False)
frame=pd.DataFrame(rows)
frame[frame.true_intent=="out_of_scope"].to_csv(reports/"validation_oos_examples.csv",index=False,encoding="utf-8-sig")
oos_rows=[]
for sub,part in frame[frame.true_intent=="out_of_scope"].groupby("sub_label"):
    oos_rows.append({"sub_label":sub,"n":len(part),"raw_correct_oos":int((part.predicted_intent=="out_of_scope").sum()),
        "accepted":int((part.decision=="accept").sum()),"clarify":int((part.decision=="clarify").sum()),
        "rejected_oos":int((part.decision=="out_of_scope").sum()),"false_accept_rate":float((part.decision=="accept").mean())})
pd.DataFrame(oos_rows).to_csv(reports/"validation_oos_by_sub_label.csv",index=False)
assert predictor.predict("")["decision"]=="clarify"
locked_paths=[art/"intent_pipeline.joblib",art/"svm_pipeline.joblib",art/"inference_config.json",
              *sorted((root/"src").glob("*.py")),*sorted((root/"data").glob("*.jsonl"))]
write_json(art/"release_lock.json",{"frozen_utc":datetime.now(timezone.utc).isoformat(),
    "threshold":cfg["threshold"],"validation_only":True,"test_evaluated":False,
    "scope":"seven-intent MiniMate, pause/resume/extend unsupported",
    "files":{str(p.relative_to(root)):file_sha(p) for p in locked_paths}})
print(pd.DataFrame(metrics).to_string(index=False))
print(pd.DataFrame(oos_rows).to_string(index=False))
print("PASS: serialized model and decisions match every validation prediction")

import json,os,numpy as np,pandas as pd
from driftguard import drift_report
rng=np.random.default_rng(7)
ref=pd.DataFrame({f"f{i}":rng.normal(0,1,3000) for i in range(6)})
# Inject drift into f1 and f4 only
cur=pd.DataFrame({f"f{i}":rng.normal(1.2 if i in (1,4) else 0,1.3 if i==4 else 1,3000) for i in range(6)})
report=drift_report(ref,cur)
detected=set(report["critical_features"]+report["warning_features"])
truth={"f1","f4"}
metrics={"injected_drift_features":sorted(truth),"detected_drift_features":sorted(detected),"detection_recall":round(len(detected&truth)/len(truth),4),"false_positives":sorted(detected-truth),"recommended_action":report["recommended_action"],"feature_report":report["features"]}
os.makedirs("results",exist_ok=True); json.dump(metrics,open("results/metrics.json","w"),indent=2)
print(json.dumps(metrics,indent=2))

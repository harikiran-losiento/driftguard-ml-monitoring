import json,numpy as np,pandas as pd
from driftguard import drift_report
rng=np.random.default_rng(42)
ref=pd.DataFrame({"age":rng.normal(35,8,2000),"income":rng.normal(60000,15000,2000),"tenure":rng.normal(24,10,2000)})
cur=pd.DataFrame({"age":rng.normal(36,8,2000),"income":rng.normal(82000,18000,2000),"tenure":rng.normal(25,10,2000)})
print(json.dumps(drift_report(ref,cur),indent=2))

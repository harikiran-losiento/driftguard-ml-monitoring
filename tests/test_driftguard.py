import numpy as np,pandas as pd
from driftguard import drift_report
def test_detects_shift():
    rng=np.random.default_rng(1)
    ref=pd.DataFrame({"x":rng.normal(0,1,1000)})
    cur=pd.DataFrame({"x":rng.normal(2,1,1000)})
    assert drift_report(ref,cur)["recommended_action"]=="RETRAIN"

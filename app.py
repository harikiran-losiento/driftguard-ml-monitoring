import streamlit as st,numpy as np,pandas as pd
from driftguard import drift_report
st.title("DriftGuard ML Monitoring")
shift=st.slider("Income distribution shift",0,40000,20000,1000)
rng=np.random.default_rng(42)
ref=pd.DataFrame({"age":rng.normal(35,8,2000),"income":rng.normal(60000,15000,2000)})
cur=pd.DataFrame({"age":rng.normal(35,8,2000),"income":rng.normal(60000+shift,15000,2000)})
st.json(drift_report(ref,cur))

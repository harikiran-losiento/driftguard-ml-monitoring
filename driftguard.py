import numpy as np
from scipy.stats import ks_2samp

def psi(expected, actual, bins=10):
    breakpoints=np.quantile(expected,np.linspace(0,1,bins+1))
    breakpoints[0],breakpoints[-1]=-np.inf,np.inf
    e=np.histogram(expected,breakpoints)[0]/len(expected)
    a=np.histogram(actual,breakpoints)[0]/len(actual)
    e=np.clip(e,1e-6,None); a=np.clip(a,1e-6,None)
    return float(np.sum((a-e)*np.log(a/e)))

def severity(score):
    return "stable" if score<0.1 else "warning" if score<0.25 else "critical"

def drift_report(reference, current):
    report={}
    for col in reference.columns:
        score=psi(reference[col].values,current[col].values)
        ks=float(ks_2samp(reference[col],current[col]).statistic)
        report[col]={"psi":round(score,4),"ks":round(ks,4),"severity":severity(score)}
    critical=[c for c,v in report.items() if v["severity"]=="critical"]
    warning=[c for c,v in report.items() if v["severity"]=="warning"]
    action="RETRAIN" if critical else "MONITOR" if warning else "NO_ACTION"
    return {"features":report,"critical_features":critical,"warning_features":warning,"recommended_action":action}

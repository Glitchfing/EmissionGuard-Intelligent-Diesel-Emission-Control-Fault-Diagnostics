"""Correctness-checked rolling mean benchmarks."""
import time
import numpy as np
import pandas as pd

def rolling_naive(x,w):
    out=np.empty(len(x))
    for i in range(len(x)): out[i]=np.mean(x[max(0,i-w+1):i+1])
    return out

def rolling_prefix(x,w):
    x=np.asarray(x,float); sums=np.concatenate(([0.],np.cumsum(x)))
    idx=np.arange(len(x)); starts=np.maximum(0,idx-w+1)
    return (sums[idx+1]-sums[starts])/(idx-starts+1)

def rolling_streaming(x,w):
    out=np.empty(len(x)); total=0.
    for i,v in enumerate(x):
        total+=v
        if i>=w: total-=x[i-w]
        out[i]=total/min(i+1,w)
    return out

def run_benchmarks(sizes=(10000,100000), windows=(10,30,60), repetitions=3):
    rows=[]; rng=np.random.default_rng(5)
    for n in sizes:
        x=rng.normal(size=n)
        for w in windows:
            expected=rolling_prefix(x,w)
            for name,fn in [("naive",rolling_naive),("prefix_sum",rolling_prefix),("streaming",rolling_streaming)]:
                if name=="naive" and n>100000: continue
                got=fn(x,w)
                if not np.allclose(got,expected,rtol=1e-9,atol=1e-9): raise AssertionError(f"{name} incorrect")
                times=[]
                for _ in range(repetitions):
                    t=time.perf_counter(); fn(x,w); times.append(time.perf_counter()-t)
                rows.append({"n":n,"window":w,"algorithm":name,"median_seconds":float(np.median(times)),"iqr_seconds":float(np.percentile(times,75)-np.percentile(times,25))})
    return pd.DataFrame(rows)

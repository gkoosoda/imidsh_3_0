import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from preprocessing import filter_savgol, find_vertical_boundaries
from detection import extract_sinusoids_robust

def remove_short_runs(m, minlen):
    m=m.copy()
    for r in range(m.shape[0]):
        row=m[r]; changed=True
        while changed:
            changed=False
            idx=np.flatnonzero(np.diff(row))+1
            edges=np.r_[0,idx,len(row)]
            for a,b in zip(edges[:-1],edges[1:]):
                if b-a<minlen and a>0 and b<len(row):
                    row[a:b]=row[a-1]; changed=True; break
    return m

def binarize_improved(f, window=300, k_offset=0.0, min_len=15, gate=2.0):
    bg=gaussian_filter1d(f, window/6, axis=1, mode='nearest')
    d=f-bg
    # оценка шума после фильтра: разность соседних отсчётов (MAD)
    noise=1.4826*np.median(np.abs(np.diff(d,axis=1)))/np.sqrt(2)
    # локальный контраст, усреднённый по секторам
    loc=np.sqrt(uniform_filter1d((d**2).mean(0), 61))
    valid=loc>gate*max(noise,1e-6)
    m=(d>k_offset*loc).astype(np.uint8)
    # гистерезис: в «мёртвой зоне» |d|<0.5*noise сохраняем предыдущий класс
    for r in range(m.shape[0]):
        for i in range(1,m.shape[1]):
            if abs(d[r,i])<0.5*noise: m[r,i]=m[r,i-1]
    m=remove_short_runs(m,min_len)
    return m, valid

def run_improved(img, seed=0):
    np.random.seed(seed)
    f=filter_savgol(img,51,3)
    m,valid=binarize_improved(f)
    b=find_vertical_boundaries(m)
    b=b*valid[None,:]
    sin=extract_sinusoids_robust(b,45,3.0,5,9.0)
    return f,m,b,[(2*a,p,c) for a,p,c in sin],valid

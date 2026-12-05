import json, numpy as np, time
from multiprocessing import Pool
import mqrdm_jpeg as J
from steganalysis import cover_set
COVERS,_=cover_set()
CH=[None,60,65,70,72,75,78,80,85,90,95]
def one(k):
    c=COVERS[k]; msg=np.random.default_rng(50_000+k).bytes(64)
    out={}
    for mf in [6,8]:
        p=J.JParams(strict=False, max_freq=mf)
        try:
            st,_,info=J.embed(c,msg,f'r{k}',p)
            out[mf]=[int(J.extract(J.channel(st,qf),f'r{k}',p)==msg) for qf in CH]
            out[f'v{mf}']=info['verified']
        except Exception:
            out[mf]=[0]*len(CH); out[f'v{mf}']=False
    return out
if __name__=='__main__':
    idx=list(range(0,300,2))  # 150 images
    t=time.time()
    with Pool(2) as pool: res=pool.map(one,idx,chunksize=2)
    summ={}
    for mf in [6,8]:
        summ[f'max_freq{mf}']=[100*float(np.mean([r[mf][c] for r in res])) for c in range(len(CH))]
        summ[f'verified{mf}']=100*float(np.mean([r[f'v{mf}'] for r in res]))
    out=dict(n=len(idx),channels=['lossless' if c is None else c for c in CH],summary=summ,seconds=time.time()-t)
    json.dump(out,open('rob_band.json','w'),indent=1)
    for mf in [6,8]:
        print(f"max_freq{mf} verified={summ[f'verified{mf}']:.0f}% "+" ".join(f"{x:.0f}" for x in summ[f'max_freq{mf}']))

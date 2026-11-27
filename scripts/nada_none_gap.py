"""Gap between each "none" return (analysis/nada.py) and the nearest obstacle surface of the map in front of the radar.
Adds none_gap to tcc1/figures/data/tab_nada.json. Run from the repository root after python -m analysis.nada --export."""
import numpy as np, pandas as pd, sys
sys.path.insert(0,'.')
from analysis import common as C, geometry as G, truth as TR, labels as L, nada as NA
from analysis.maps import TakeMaps, interp_poses
D=pd.read_parquet(NA.path()); D=D[D.nothing_class=='none']
tags=C.load_tags(required=False); trc=TR.t_rc(); out=[]
for take,gt in D.groupby('take'):
    tm=TakeMaps(take,'pi3x'); tm.fit_scale(tags); t_kf=tm.t[tm.kf]; clouds={}
    for rec,g in gt.groupby('rec'):
        tt=L.load_profile('analysis-v6/profiles',rec)['t']
        for f,gf in g.groupby('f'):
            T=float(tt[int(f)]); i=int(tm.kf[int(np.argmin(np.abs(t_kf-T)))])
            P,tk,hh,s_w,t_w,c2w_w,pl_w=TR.window_cloud(tm,take,tm.owner[i][0],clouds)
            if not (t_w.min()-0.05<=T<=t_w.max()+0.05): 
                out+= [dict(take=take,gap=np.nan,inbeam=np.nan)]*len(gf); continue
            Tw=interp_poses(t_w,c2w_w,np.array([T]))[0]
            sel=(np.abs(tk-T)<=TR.ARC_WINDOW_S)&(hh>TR.H_OBS_MIN)
            V=G.to_radar((P[sel]-Tw[:3,3])@Tw[:3,:3]*s_w,trc); V=V[V[:,2]>=0]
            r,az,el=G.polar(V); a=np.maximum(np.abs(az),np.abs(el))
            for rr in gf.r:
                d=np.abs(r-rr); j=np.argmin(d) if len(d) else None
                out.append(dict(take=take,gap=float(d[j]) if j is not None else np.nan, inbeam=float(a[j]<=45) if j is not None else np.nan))
O=pd.DataFrame(out)
for take,g in O.groupby('take'):
    x=g.gap.dropna(); print(take,len(g),'gap quartiles (m)',np.percentile(x,[10,25,50,75,90]).round(2),' share gap<=0.20',round((x<=0.20).mean(),2),' nearest in ±45',round(g.inbeam.mean(),2))
import json, pathlib
p=next((q for q in (pathlib.Path('../../UTFPR/tcc1/figures/data/tab_nada.json'), pathlib.Path('../tcc1/figures/data/tab_nada.json')) if q.exists()), None)
if p:
    J=json.loads(p.read_text())
    J['none_gap']={t:dict(n=int(len(g)), gap_q10_25_50_75_90=[float(v) for v in np.percentile(g.gap.dropna(),[10,25,50,75,90])],
        share_within_0_20=float((g.gap.dropna()<=0.20).mean()), nearest_in_45=float(g.inbeam.mean())) for t,g in O.groupby('take')}
    p.write_text(json.dumps(J, indent=1))

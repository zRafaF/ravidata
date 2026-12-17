"""Where the 'nothing' returns (raw 12 dB, +-45 deg labels, carried walks) come from (TCC 2, 2026-11-26).
For a sample of frames (every STEP-th frame with a 'nothing' return), the local map (+-4 s keyframes, Pi3X) is searched
for obstacle points (> 0.12 m above the floor) at the return's range +-8 cm in any direction: inside +-45 deg (hidden by
the first-surface rule), 45-60 deg, 60-90 deg off boresight, behind the radar, only floor points, or none.
Run from the repository root: python scripts/nada_fora_do_feixe.py [STEP]. Writes tcc1/figures/data/tab_nada.json."""
import pathlib
import numpy as np, pandas as pd, sys, time, json
sys.path.insert(0,'.')
from analysis import common as C, geometry as G, truth as TR, labels as L
from analysis.maps import TakeMaps, interp_poses
R=pd.read_parquet('results/analysis-v6/labels/tables/labels_returns_raw12.parquet')
tags=C.load_tags(required=False); trc=TR.t_rc()
STEP=int(sys.argv[1]) if len(sys.argv)>1 else 4
res=[]
for take in ['indoor_course','outdoor_course']:
    tm=TakeMaps(take,'pi3x'); tm.fit_scale(tags); t_kf=tm.t[tm.kf]; clouds={}
    for rec in sorted(R[R['take']==take].rec.unique()):
        prof=L.load_profile('analysis-v6/profiles',rec); tt=prof['t']
        g=R[(R.rec==rec)&(R.label_45=='nothing')]
        frames=sorted(g.f.unique())[::STEP]
        for f in frames:
            gf=g[g.f==f]; T=tt[int(f)]
            i=int(tm.kf[int(np.argmin(np.abs(t_kf-T)))])
            P,tk,hh,s_w,t_w,c2w_w,pl_w=TR.window_cloud(tm,take,tm.owner[i][0],clouds)
            if not (t_w.min()-0.05<=T<=t_w.max()+0.05): continue
            Tw=interp_poses(t_w,c2w_w,np.array([T]))[0]
            if not np.isfinite(Tw).all(): continue
            sel=np.abs(tk-T)<=TR.ARC_WINDOW_S
            Q=(P[sel]-Tw[:3,3])@Tw[:3,:3]*s_w
            V=G.to_radar(Q,trc); r,az,el=G.polar(V); h=hh[sel]
            ang=np.degrees(np.arccos(np.clip(V[:,2]/np.maximum(np.linalg.norm(V,axis=1),1e-9),-1,1)))  # off-boresight angle
            a=np.maximum(np.abs(az),np.abs(el))
            for _,x in gf.iterrows():
                m=np.abs(r-x.r)<=0.08; ob=m&(h>TR.H_OBS_MIN)
                cls=('in45' if (ob&(a<=45)).any() else 'b45_60' if (ob&(a<=60)).any() else
                     'b60_90' if (ob&(ang<=90)).any() else 'behind' if ob.any() else
                     'floor_only' if m.any() else 'none')
                res.append(dict(take=take,rec=rec,f=int(f),r=x.r,snr=x.snr_db,zd=x.zero_doppler,cls=cls))
    print(take,'done',len(res),flush=True)
D=pd.DataFrame(res)
D['near']=D.r<0.6
for take,g in D.groupby('take'):
    print(take, len(g), g.cls.value_counts(normalize=True).round(3).to_dict())
    print('   r>=0.6:', g[~g.near].cls.value_counts(normalize=True).round(3).to_dict(), ' n', (~g.near).sum())
    print('   r<0.6 :', g[g.near].cls.value_counts(normalize=True).round(3).to_dict(), ' n', g.near.sum(), ' zeroDoppler', round(g[g.near].zd.mean(),2) if g[g.near].zd.notna().any() else None)
p=next((q for q in (pathlib.Path('../../UTFPR/tcc1/figures/data'), pathlib.Path('../tcc1/figures/data')) if q.exists()), None)
out={take: dict(n=int(len(g)), all=g.cls.value_counts(normalize=True).round(3).to_dict(),
     far=g[~g.near].cls.value_counts(normalize=True).round(3).to_dict(), n_far=int((~g.near).sum()),
     near=g[g.near].cls.value_counts(normalize=True).round(3).to_dict(), n_near=int(g.near.sum()),
     near_zero_doppler=float(g[g.near].zd.mean()) if g[g.near].zd.notna().any() else None) for take, g in D.groupby('take')}
if p: (p/'tab_nada.json').write_text(json.dumps(dict(step=STEP, near_m=0.6, classes=['in45','b45_60','b60_90','behind','floor_only','none'], takes=out), indent=1))

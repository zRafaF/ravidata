"""Ceiling that the ground truth's own error puts on the nearest-obstacle recall (TCC 2, chapter 5).
Same draw as analysis/checks.py::noise (scale error of left-out tags x range, plus the pose-transport range error at the
keyframe's age; 50 draws), but for the analysis-v6 metric: the nearest obstacle (no floor) up to 3 m in the +-45 deg
beam (analysis-v5/fov45 truth), tolerance 8 cm. Writes ../tcc1/figures/data/tab_teto.json when that folder exists.
Run from the repository root: python scripts/noise_ceiling_v6.py"""
import json, pathlib
import numpy as np, pandas as pd
R='results/'
Cv=pd.read_parquet(R+'analysis-v5/checks/tables/coverage_pi3x.parquet')
Tr=pd.read_parquet(R+'analysis-v5/checks/tables/transport_pi3x.parquet')
Me=pd.read_parquet(R+'analysis-v5/checks/tables/map_check_errors.parquet')
rng=np.random.default_rng(0)
res={}
edges=np.array([0,0.5,1,2,3,4.0001])
for run in ['analysis-v4','analysis-v5/fov45']:
    T=pd.read_parquet(R+run+'/tables/truth_frames.parquet')
    T=T[T['take'].isin(['indoor_course','outdoor_course'])].copy()
    for take,cv in Cv.groupby('take'):
        rel=Me[(Me['take']==take)&(Me.model=='pi3x')&(Me.kind=='lowo')]; rel=(rel.err/rel.tag_z).to_numpy()
        tr=Tr[Tr['take']==take]; b=np.digitize(tr.dt.abs().to_numpy(),edges)-1; er=tr.err_r.to_numpy()
        byb={k:er[b==k] for k in np.unique(b)}
        cvm=cv.merge(T[['rec','f','arc_r','arc_complete','arc_floor_r','arc_obs_r']],on=['rec','f'],how='inner')
        nb=np.clip(np.digitize(np.abs(np.nan_to_num(cvm.near_dt.to_numpy(),nan=0.0)),edges)-1,0,4)
        for kind in ['nearest_incl_floor','obstacle_le3m']:
            if kind=='nearest_incl_floor':
                ok=cvm.arc_complete.fillna(False).astype(bool).to_numpy(); r=cvm.arc_r.to_numpy(); g=(cvm.arc_floor_r<=cvm.arc_obs_r.fillna(np.inf)).to_numpy()
            else:
                r=cvm.arc_obs_r.to_numpy(); ok=np.isfinite(r)&(r<=3); g=np.zeros(len(r),bool)
            r,g,n2=r[ok],g[ok],nb[ok]
            out=[]
            for tol in (0.08,0.10):
                hits=[]
                for _ in range(50):
                    e=r*rng.choice(rel,len(r))
                    et=np.array([rng.choice(byb[k]) if k in byb and len(byb[k]) else 0.0 for k in n2])
                    e=e+np.where(g,0.0,et); hits.append((np.abs(e)<=tol).mean())
                out.append(round(float(np.mean(hits)),3))
            print(run,take,kind,len(r),out)
            res.setdefault(run,{}).setdefault(take,{})[kind]=dict(frames=int(len(r)),ceiling_8cm=out[0],ceiling_10cm=out[1])

p=next((q for q in (pathlib.Path('../../UTFPR/tcc1/figures/data'), pathlib.Path('../tcc1/figures/data')) if q.exists()), pathlib.Path('none'))
note=("ceiling of the found / recall metric for a perfect detector, the ground truth perturbed by the scale error "
      "(left-out tags) and the transport error at the keyframe age; 50 draws; frames sampled every 10th radar frame "
      "(analysis-v5 coverage table)")
print(json.dumps(res))
if p.exists(): (p/'tab_teto.json').write_text(json.dumps(dict(note=note, runs=res), indent=1))

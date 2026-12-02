"""Post-exposure paired power-error analyses; source predictions are read-only."""
import numpy as np
import pandas as pd
from energy_gap.publication.common import *
from energy_gap.evaluation.statistics import cluster_contrast,holm

def analyze(run_id, periods, folder, root):
    rows=[];interactions=[];influence=[];heat=[];vslinear=[];inputs=[];quality=[];balanced=[]
    supported=['ridge','xgboost','extratrees','softimpute','saits','brits']
    for year,art,out in periods:
        inputs.extend([out/'point_results.parquet',art/'selection.json',out/'runtime_diagnostics.csv'])
        d=point_records(out); paired=d[(d.track=='controlled')&d.condition.isin(['matched-support-loss','random-loss'])].copy()
        empirical=d[(d.track=='empirical')&(d.condition=='empirical')&(d.target_role=='anchor')]
        u=empirical.groupby(['model','episode_id','target'])[['nmae','mae_w','rmse_w']].mean().reset_index()
        for model,g in u.groupby('model'):
            per_meter=g.groupby('target')[['nmae','mae_w','rmse_w']].mean()
            balanced.append(dict(year=year,model=model,meters=len(per_meter),**per_meter.mean().to_dict()))
        effects=[]
        for model,g in paired.groupby('model'):
            x=g.copy();x['instance_id']=x.pair_id;x['model']=x.condition
            r=cluster_contrast(x,'matched-support-loss','random-loss',5000,11,'nmae')
            r.update(year=year,point_model=model,analysis_status='post_exposure_exploratory')
            rows.append(r)
            keys=['pair_id','episode_id','target','recipient_week','source_week']
            q=g.groupby(keys+['condition']).nmae.mean().unstack('condition').dropna().reset_index()
            q['effect']=q['matched-support-loss']-q['random-loss'];q['model']=model;q['instance_id']=q.pair_id;effects.append(q)
            u=q.groupby(['episode_id','target','recipient_week']).effect.mean().reset_index()
            for col in ['target','recipient_week']:
                for group in sorted(u[col].unique()):
                    influence.append(dict(year=year,model=model,excluded_dimension=col,excluded=group,effect=u[u[col]!=group].effect.mean()))
            quality.append(dict(year=year,model=model,convergence=float(d[d.model==model].prediction_converged.mean()),
                 median_seconds=float(d[d.model==model].point_inference_seconds.median())))
        e=pd.concat(effects)
        for l,r in [('brits','xgboost'),('saits','xgboost')]:
            z=cluster_contrast(e,l,r,5000,11,'effect');z.update(year=year,analysis_status='secondary_post_exposure');interactions.append(z)
        subset=[r for r in rows if r['year']==year and r['point_model'] in supported]
        for r,p in zip(subset,holm([r['p_bootstrap'] for r in subset])):r['p_holm_six_support_models']=p
        c=d[d.track=='controlled'].copy(); c['gap_hours']=c.f_gap_steps/4
        for (model,gap,cond),g in c.groupby(['model','gap_hours','condition']):
            u=g.groupby(['episode_id','target']).nmae.mean()
            heat.append(dict(year=year,model=model,gap_hours=gap,condition=cond,nmae=u.mean(),units=len(u)))
        for model in sorted(c.model.unique()):
            if model=='linear':continue
            r=cluster_contrast(c,model,'linear',5000,11,'nmae');r.update(year=year);vslinear.append(r)
    for name,frame in [('donor_power',pd.DataFrame(rows)),('power_interactions',pd.DataFrame(interactions)),
          ('influence',pd.DataFrame(influence)),('power_grid',pd.DataFrame(heat)),('versus_linear',pd.DataFrame(vslinear)),('model_quality',pd.DataFrame(quality)),('meter_balanced',pd.DataFrame(balanced))]:save_csv(folder,name,frame)
    write_json(folder / "manifest.json", {
        "run_id": run_id,
        "research_inputs_sha256": {p.relative_to(root).as_posix(): sha(p) for p in inputs},
        "files": {p.name: sha(p) for p in sorted(folder.glob("*.csv"))},
        "prior_test_exposure": True,
        "analysis": "Post-exposure power reconstruction; six-model Holm family per period",
        "bootstrap": 5000,
    })
    print('Donor analysis complete',flush=True)


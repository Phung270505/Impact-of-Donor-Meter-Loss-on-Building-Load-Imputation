"""Point-only reporting with no calibrator or companion-study dependency."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from energy_gap.common import read_json, write_json, file_digest
from energy_gap.evaluation.prediction import load_predictions
from energy_gap.evaluation.storage import POINT_COLUMNS, concatenate_parquet
from energy_gap.evaluation.diagnostics import summarize, unit_values


def generate_report(artifacts, output, cfg, fingerprint):
    selection=read_json(artifacts/'selection.json')
    if selection['calibrated_point_models']:raise ValueError('Point-only study cannot use calibrators')
    folder=artifacts/'predictions/test';parts=[];sources=[];streams=[];runtime=[]
    for model,seed,_ in selection['matrix']:
        parts.append(load_predictions(folder,model,seed,fingerprint,columns=POINT_COLUMNS))
        prefix=f"{model}_{seed if seed is not None else 'det'}"
        lock=read_json(folder/(prefix+'.json'))
        sources.extend(folder/name for name in lock['sha256'] if name.endswith('.parquet'))
        h=hashlib.sha256()
        for name in sorted(lock['sha256']):
            if name.endswith('.npz'):
                with np.load(folder/name) as stored:
                    h.update(stored['target_prediction'].tobytes());h.update(stored['offsets'].tobytes())
        streams.append(dict(model=model,seed=seed,target_prediction_float32_sha256=h.hexdigest()))
    point=pd.concat(parts,ignore_index=True)
    if point.duplicated(['instance_id','model','seed']).any():raise ValueError('Duplicate point records')
    if not np.isfinite(point[['nmae','mae_w','rmse_w']]).all().all():raise ValueError('Nonfinite point metrics')
    concatenate_parquet(sources,output/'point_results.parquet')
    point['cohort']=np.where(point.target_role.eq('supplemental'),'supplemental','anchor')
    groups=['track','condition','model','cohort']
    metrics=[c for c in ['nmae','mae_w','rmse_w','normalized_energy_error','energy_error_kwh',
        'signed_energy_bias_kwh','point_inference_seconds','probe_seconds','inference_seconds'] if c in point]
    summary=summarize(point,groups,metrics);units=unit_values(point,groups,metrics)
    p90=units.groupby(groups,dropna=False).energy_error_kwh.quantile(.9).rename('energy_error_p90_kwh').reset_index()
    summary.merge(p90,on=groups).to_csv(output/'point_metrics.csv',index=False)
    for model,g in point.groupby('model'):
        runtime.append(dict(model=model,convergence_rate=float(g.prediction_converged.mean()),
            prediction_converged=float(g.prediction_converged.mean()),point_inference_seconds=float(g.point_inference_seconds.mean()),
            total_seconds=float(g.point_inference_seconds.sum()),records=len(g)))
    pd.DataFrame(runtime).to_csv(output/'runtime_diagnostics.csv',index=False)
    write_json(output/'prediction_equivalence.json',dict(records=streams,
        distinct_prediction_streams=len({s['target_prediction_float32_sha256'] for s in streams})))
    write_json(output/'report_complete.json',dict(status='complete',fingerprint=fingerprint,
        paper_id=cfg['research']['paper_id'],scope='point_only',rows=len(point),matrix=selection['matrix'],result_reuse='own_run_only'))


def aggregate_study(artifacts,output,cfg,fingerprint):
    folders=[Path('.')]+[Path('folds')/f['name'] for f in cfg['validation']['folds']];reports=[]
    for relative in folders:
        report=read_json(output/relative/'report_complete.json');identity=read_json(artifacts/relative/'identity.json')
        if report['status']!='complete' or report['fingerprint']!=identity['fingerprint']:
            raise ValueError('Incomplete point-study fold: '+str(relative))
        reports.append(dict(period=str(relative),report_sha256=file_digest(output/relative/'report_complete.json')))
    from energy_gap.pipeline.budget import load_training_ledger
    ledger=load_training_ledger()
    prefix=artifacts.name
    jobs=[j for j in ledger['jobs'] if j['run_id']==prefix or j['run_id'].startswith(prefix+'__')]
    write_json(output/'resources.json',dict(paper_id=cfg['research']['paper_id'],jobs=len(jobs),
        run_training_seconds=sum(j['charged_seconds'] for j in jobs),cost_policy='own-study ledger; includes tuning, failures and retries'))
    write_json(output/'study_complete.json',dict(status='complete',execution_mode=cfg['execution']['mode'],
        fingerprint=fingerprint,paper_id=cfg['research']['paper_id'],declared_runs=len(folders),completed_runs=len(reports),
        reports=reports,result_reuse='own_run_only'))
    write_json(output/'suite_manifest.json',dict(sha256={name:file_digest(output/name) for name in ['study_complete.json','resources.json']}))

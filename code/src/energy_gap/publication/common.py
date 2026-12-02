from __future__ import annotations
from pathlib import Path
import hashlib
import json
import os
import time
from contextlib import contextmanager
import numpy as np
import pandas as pd

from energy_gap.paths import (active_paper, study_root, artifact_root, evidence_root, run_artifacts, run_output, validate_run_id, assert_owned_input)
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RUN = os.environ.get('ENERGY_GAP_SOURCE_RUN') or (
    json.loads((artifact_root()/'study_state.json').read_text('utf-8')).get('run_id','pending')
    if (artifact_root()/'study_state.json').is_file() else 'pending')
PAPERS = ('donor_imputation', 'energy_reliability')
DISPLAY = {'linear':'Linear','seasonal':'Seasonal','seasonal_blend':'Blend','ridge':'Ridge',
 'xgboost':'XGBoost','kalman':'Seasonal Kalman','softimpute':'SoftImpute','extratrees':'ExtraTrees',
 'saits':'SAITS','brits':'BRITS','pooled_scale':'Pooled scale','cqr_gap':'Gap/context CQR',
 'cqr':'Availability CQR','path_full':'Path Full','sensitivity_cqr':'Sensitivity CQR',
 'conditional_path':'Conditional Path','cqr_conditional':'Covariance CQR',
 'block_bootstrap':'Block bootstrap','local_weighted':'Local weighted'}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''): h.update(block)
    return h.hexdigest()

def write_json(path,data):
    from energy_gap.common import write_json as atomic
    atomic(Path(path),data)

def read_json(path): return json.loads(Path(path).read_text('utf-8'))
def paper_dir(name):
    if name not in PAPERS: raise ValueError(name)
    if name!=active_paper():raise ValueError('Cross-paper access refused: '+name)
    return ROOT/('paper_'+name)

def period_paths(run_id=DEFAULT_RUN):
    if Path(run_id).name!=run_id or '/' in run_id or '\\' in run_id: raise ValueError('Invalid run ID')
    art=run_artifacts(run_id); out=run_output(run_id)
    done=read_json(out/'study_complete.json')
    assert done['status']=='complete' and done['execution_mode']=='full'
    cfg=read_json(art/'config.json')
    assert cfg['research']['paper_id']==active_paper(),'Foreign paper source config'
    assert done['declared_runs']==done['completed_runs']==1+len(cfg['validation']['folds'])
    for year,rel in [('2021',Path('folds/temporal_2021')),('2022',Path('folds/temporal_2022')),('2023',Path('.'))]:
        a,o=art/rel,out/rel
        snap=a/'source_snapshot'; manifest=read_json(snap/'snapshot.json')
        for name,digest in manifest['sha256'].items():
            assert sha(snap/name)==digest, f'Historical source snapshot changed: {name}'
        report=read_json(o/'report_complete.json');identity=read_json(a/'identity.json')
        assert report['status']=='complete' and report['fingerprint']==identity['fingerprint']
        for receipt_path in (a/'jobs').glob('*.receipt.json'):
            descriptor=read_json(receipt_path.with_name(receipt_path.name.replace('.receipt.json','.json')))
            if descriptor['stage'] in ('report','point_report','aggregate','point_aggregate','science'):
                receipt=read_json(receipt_path);assert receipt['status']=='complete'
                for source,expected in receipt['outputs'].items():
                    assert sha(assert_owned_input(source))==expected,source
        yield year,a,o

def point_records(out, extra=()):
    cols=['instance_id','pair_id','episode_id','source_week','recipient_week','target','track','condition',
      'model','seed','target_role','calibration_selected','functional_group','load_stratum','f_gap_steps',
      'nmae','mae_w','rmse_w','normalized_energy_error','energy_error_kwh','signed_energy_bias_kwh',
      'energy_scale_kwh','prediction_converged','point_inference_seconds','probe_seconds']
    import pyarrow.parquet as pq
    names=pq.ParquetFile(out/'point_results.parquet').schema_arrow.names
    return pd.read_parquet(out/'point_results.parquet',columns=list(dict.fromkeys(c for c in [*cols,*extra] if c in names)))

def save_csv(folder,name,frame):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    path=folder/(name+'.csv'); frame.to_csv(path,index=False,float_format='%.12g',lineterminator='\n')
    return path

def seal(folder,run_id,inputs,**meta):
    validate_run_id(run_id)
    folder=Path(folder)
    record=dict(run_id=run_id,research_inputs_sha256={str(assert_owned_input(p).relative_to(ROOT)).replace('\\','/'):sha(p) for p in inputs},
      files={p.name:sha(p) for p in sorted(folder.glob('*.csv'))},prior_test_exposure=True,**meta)
    write_json(folder/'manifest.json',record);return record

def verify_seal(folder):
    assert_owned_input(folder)
    m=read_json(Path(folder)/'manifest.json')
    validate_run_id(m['run_id'])
    for p,d in m['research_inputs_sha256'].items(): assert sha(assert_owned_input(ROOT/p))==d,p
    for p,d in m['files'].items(): assert sha(Path(folder)/p)==d,p
    return m

@contextmanager
def tracked_fit(label,run_id):
    """Use the paper-owned durable ledger and charge failed fits as well."""
    from energy_gap.pipeline.budget import TrainingBudget
    cfg=read_json(run_artifacts(DEFAULT_RUN)/'config.json')
    import threading
    from energy_gap.pipeline.study import acquire_lock
    lock=artifact_root()/'study.lock'
    acquire_lock(lock)
    try:ledger=TrainingBudget(cfg); job=ledger.reserve(run_id,label)
    except BaseException:
        lock.unlink(missing_ok=True);raise
    t=time.monotonic();stop=threading.Event();errors=[]
    def beat():
        while not stop.wait(10):
            try:ledger.heartbeat(job,time.monotonic()-t)
            except Exception as exc:errors.append(exc);return
    worker=threading.Thread(target=beat,daemon=True);worker.start()
    try:
        yield
    except BaseException:
        stop.set();worker.join()
        ledger.finish(job,time.monotonic()-t,'failed');raise
    else:
        stop.set();worker.join();ledger.finish(job,time.monotonic()-t,'complete')
        if errors:raise RuntimeError('Training ledger heartbeat failed') from errors[0]
    finally:lock.unlink(missing_ok=True)

def style():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt, font_manager
    font=font_manager.findfont('Arial',fallback_to_default=False)
    plt.rcParams.update({'font.family':'Arial','font.size':9,'axes.labelsize':9,'axes.titlesize':10,
      'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'ps.fonttype':42,
      'svg.fonttype':'path','svg.hashsalt':'honda-two-papers','axes.spines.top':False,'axes.spines.right':False})
    return plt,font

def save_figure(fig,directory,name):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    for ext in ('pdf', 'png'):
        kwargs=dict(dpi=300,bbox_inches='tight',facecolor='white')
        if ext=='pdf': kwargs['metadata']={'CreationDate':None,'ModDate':None}
        fig.savefig(directory/(name+'.'+ext),**kwargs)
    import matplotlib.pyplot as plt
    plt.close(fig)

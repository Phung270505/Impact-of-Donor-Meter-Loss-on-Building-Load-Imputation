"""Fixed-hyperparameter iteration audit: primary 500 versus shorter 50 iterations."""
import time
import copy
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
from energy_gap.publication.common import *


def experiment(art, out, cache, folder, root):
    folder.mkdir(parents=True, exist_ok=True)
    selection=read_json(art/'selection.json');selected=selection['tuned_parameters']['softimpute']
    checkpoint=next(path for model,seed,path in selection['matrix'] if model=='softimpute')
    path=art/'models'/checkpoint;info=read_json(path.with_suffix('.json'));assert sha(path)==info['sha256']
    inputs=[path,art/'controlled/manifest.parquet',art/'controlled/masks.npz',out/'point_results.parquet',cache/'values.parquet']
    recipe=dict(version=2,inputs={p.relative_to(root).as_posix():sha(p) for p in inputs},primary_iterations=500,audit_iterations=50,selected=selected)
    if (folder/'complete.json').exists():
        done=read_json(folder/'complete.json');assert done['recipe']==recipe
        assert done['csv_sha256']==sha(folder/'instances.csv');return
    contract=folder/'recipe.json'
    if contract.exists():assert read_json(contract)==recipe
    else:
        assert not (folder/'instances.csv').exists(),'Unsealed partial iteration audit'
        write_json(contract,recipe)
    model=joblib.load(path);assert model.params.get('softimpute_max_iterations',500)==500
    model=copy.deepcopy(model);model.params['softimpute_max_iterations']=50
    frame=pd.read_parquet(inputs[-1]);manifest=pd.read_parquet(inputs[1]).query("split=='test'")
    masks=np.load(inputs[2])['masks'];base=point_records(out);base=base[(base.model=='softimpute')&(base.track=='controlled')].set_index('instance_id')
    assert base.index.is_unique and set(base.index)==set(manifest.instance_id)
    rows=pd.read_csv(folder/'instances.csv').to_dict('records') if (folder/'instances.csv').exists() else []
    done={r['instance_id'] for r in rows};assert len(done)==len(rows) and done<=set(base.index)
    started=time.monotonic()
    for r in tqdm(list(manifest.itertuples()),desc='SoftImpute 50 vs 500',unit='scenario',mininterval=10):
        if r.instance_id in done:continue
        w=frame.iloc[r.position:r.position+672];truth=w.to_numpy();mask=masks[r.mask_index];obs=truth.copy();obs[mask]=np.nan
        j=r.target_index;score=mask[:,j];t=time.perf_counter();prediction=model.impute(obs,w.index);seconds=time.perf_counter()-t
        good=np.isfinite(obs);assert np.array_equal(prediction[good],obs[good])
        errors=(prediction[score,j]-truth[score,j])/model.scale[j];assert np.isfinite(errors).all()
        b=base.loc[r.instance_id]
        rows.append(dict(instance_id=r.instance_id,episode_id=r.episode_id,target=r.target,condition=r.condition,
            nmae_50=float(np.abs(errors).mean()),converged_50=model.last_diagnostics['converged'],iterations_50=model.last_diagnostics['iterations'],seconds_50=seconds,
            nmae_500=b.nmae,converged_500=b.prediction_converged))
        if len(rows) % 64 == 0:
            save_rows(folder, pd.DataFrame(rows))
    d = pd.DataFrame(rows)
    assert len(d) == len(manifest)
    save_rows(folder, d)
    write_json(folder/'complete.json',dict(recipe=recipe,instances=len(d),csv_sha256=sha(folder/'instances.csv'),training=False,
        additional_inference_seconds=time.monotonic()-started,
        nmae_50=float(d.groupby('episode_id').nmae_50.mean().mean()),nmae_500=float(d.groupby('episode_id').nmae_500.mean().mean()),
        convergence_50=float(d.converged_50.mean()),convergence_500=float(d.converged_500.mean())))


def save_rows(folder, rows):
    temporary = folder / "instances.csv.tmp"
    rows.to_csv(temporary, index=False)
    temporary.replace(folder / "instances.csv")


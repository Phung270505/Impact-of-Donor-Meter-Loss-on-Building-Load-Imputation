"""Runtime checks for separation of the two scientific executions."""
from energy_gap.paths import (
    ROOT, PAPER_IDS, active_paper, study_root, artifact_root, output_root,
    evidence_root, run_artifacts, assert_owned_input, validate_ownership,
)


def verify_independence(cfg):
    validate_ownership(cfg)
    name=active_paper(); other=next(p for p in PAPER_IDS if p!=name)
    for path in (artifact_root(),output_root(),evidence_root()):
        if not path.is_relative_to(study_root()):raise ValueError('Unscoped scientific output')
    rejected=[]
    for bad in (ROOT/('paper_'+other)/'results',ROOT/'artifacts/runs',ROOT/'output',ROOT/'data/publication_evidence'):
        try:assert_owned_input(bad)
        except ValueError:rejected.append(str(bad.relative_to(ROOT)))
        else:raise ValueError('Foreign scientific input was accepted')
    for foreign in ('honda_20261117_155832_920317',other+'_example'):
        try:run_artifacts(foreign)
        except ValueError:pass
        else:raise ValueError('Foreign run identifier was accepted')
    if name=='donor_imputation' and cfg['research']['calibrated_models']:
        raise ValueError('Power study cannot depend on energy calibration')
    return dict(paper_id=name,status='passed',result_reuse='own_run_only',
        artifact_root=str(artifact_root()),output_root=str(output_root()),evidence_root=str(evidence_root()),
        config=str(study_root()/'config/honda.yaml'),point_selection_metric=cfg['point_selection_metric'],
        manifest_seed=cfg['manifest_seed'],sampling_seed=cfg['sampling_seed'],rejected_inputs=rejected,
        shared_inputs=['source library','raw measurements','audited observation cache'],
        statistical_note='Separate execution on the same Honda facility is not independent facility replication')

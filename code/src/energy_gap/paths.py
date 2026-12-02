"""Ownership boundaries for independent paper executions.

Only source code, source measurements and audited observation caches are shared.
No default points to the abandoned shared experiment.
"""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[2]
PAPER_IDS = ('donor_imputation', 'energy_reliability')


def active_paper():
    name = os.environ.get('ENERGY_GAP_PAPER')
    if name not in PAPER_IDS:
        raise ValueError('Select --paper donor_imputation or --paper energy_reliability')
    return name


def study_root():
    return ROOT / ('paper_' + active_paper())


def artifact_root():
    return study_root() / 'artifacts'


def output_root():
    return study_root() / 'output'


def evidence_root():
    return study_root() / 'evidence'


def config_path():
    return study_root() / 'config/honda.yaml'


def validate_run_id(run_id):
    if (not isinstance(run_id, str) or Path(run_id).name != run_id
            or '/' in run_id or '\\' in run_id
            or not run_id.startswith(active_paper() + '_')):
        raise ValueError('Run ID does not belong to the selected paper: ' + str(run_id))
    return run_id


def run_artifacts(run_id):
    return artifact_root() / 'runs' / validate_run_id(run_id)


def run_output(run_id):
    return output_root() / validate_run_id(run_id)


def assert_owned_input(path):
    """Refuse companion-paper artifacts and retired global scientific results."""
    path = Path(path).resolve()
    for other in PAPER_IDS:
        if other != active_paper() and path.is_relative_to(ROOT / ('paper_' + other)):
            raise ValueError('Cross-paper scientific input is forbidden: ' + str(path))
    for old in ('artifacts/runs', 'artifacts/final_source', 'output', 'data/publication_evidence'):
        if path.is_relative_to(ROOT / old):
            raise ValueError('Shared/retired experiment input is forbidden: ' + str(path))
    return path


def validate_ownership(cfg):
    name = active_paper()
    if cfg.get('research', {}).get('paper_id') != name:
        raise ValueError('Configuration belongs to another paper')
    expected = 'power' if name == 'donor_imputation' else 'energy'
    if cfg.get('point_selection_metric') != expected:
        raise ValueError('Wrong validation objective for ' + name)
    for key in ('data_root', 'cache_dir', 'registry'):
        assert_owned_input(ROOT / cfg[key])

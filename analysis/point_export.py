"""Export only this paper's point reconstruction evidence."""
from energy_gap.publication.common import *


def export(run_id, periods, destination, root):
    if active_paper()!='donor_imputation':raise ValueError('Wrong point-evidence owner')
    inputs={};tables={};bench=[];points=[];runtime=[]
    def use(path):
        path=assert_owned_input(path);inputs[path.relative_to(root).as_posix()]=sha(path);return path
    for year,art,out in periods:
        m=pd.read_parquet(use(art/'benchmark/manifest.parquet'))
        cm=pd.read_parquet(use(art/'controlled/manifest.parquet'))
        audit=read_json(use(art/'benchmark/benchmark.json'))
        anchor=m[m.split.eq('test')&m.condition.eq('empirical')&m.target_role.eq('anchor')].drop_duplicates('episode_id')
        ctrl=cm[cm.split.eq('test')];top=anchor.target.value_counts(normalize=True)
        bench.append(dict(year=int(year),empirical_sources=len(anchor),
            empirical_target_instances=int(m[m.split.eq('test')&m.condition.eq('empirical')].shape[0]),
            multi_meter_sources=int(anchor.source_meter_count.gt(1).sum()),empirical_targets=anchor.target.nunique(),
            empirical_source_weeks=anchor.source_week.nunique(),empirical_recipient_weeks=anchor.recipient_week.nunique(),
            median_gap_hours=float(anchor.scored_points.median()/4),fraction_gap_le_1h=float(anchor.scored_points.le(4).mean()),
            top_two_share=float(top.iloc[:2].sum()),top_target=str(top.index[0]) if len(top) else '',
            controlled_units=ctrl.episode_id.nunique(),controlled_targets=ctrl.target.nunique(),
            controlled_blocks=ctrl.recipient_week.nunique(),selected_sources=audit['selected_counts']['test'],source_pool=audit['source_counts']['test']))
        points.append(pd.read_csv(use(out/'point_metrics.csv')).assign(year=int(year)))
        runtime.append(pd.read_csv(use(out/'runtime_diagnostics.csv')).assign(year=int(year)))
        use(out/'point_results.parquet');use(out/'report_complete.json');use(art/'selection.json')
    tables.update(benchmark=pd.DataFrame(bench),point=pd.concat(points,ignore_index=True),runtime=pd.concat(runtime,ignore_index=True))
    use(periods[-1][1]/'config.json')
    for key,frame in tables.items():save_csv(destination,key,frame)
    write_json(destination/'manifest.json',dict(run_id=run_id,paper_id=active_paper(),
        research_inputs_sha256=inputs,derived_tables={k:dict(rows=len(v),sha256=sha(destination/(k+'.csv'))) for k,v in tables.items()},
        prior_test_exposure=True))
    print('Independent point evidence exported:',run_id,flush=True)

"""Projected analysis tables and batch-wise archival concatenation.

Full records remain on disk. Analysis never needs repeated residual paths,
normalization recipes or probe descriptions in every calibration-method row.
"""

from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from energy_gap.pipeline.progress import publish_progress

IDENTIFIERS = [
    "instance_id",
    "episode_id",
    "source_week",
    "recipient_week",
    "target",
    "functional_group",
    "track",
    "condition",
    "model",
    "calibrator",
    "calibration_reference",
    "point_branch",
    "transfer_group",
    "pair_id",
    "split",
]
POINT_COLUMNS = IDENTIFIERS + [
    "seed",
    "augmentation",
    "target_role",
    "calibration_selected",
    "energy_reference",
    "energy_estimate",
    "energy_scale_kwh",
    "energy_error_kwh",
    "normalized_energy_error",
    "nmae",
    "mae_w",
    "rmse_w",
    "signed_energy_bias_kwh",
    "point_inference_seconds",
    "probe_seconds",
    "inference_seconds",
    "prediction_converged",
    "model_resource_limited",
    "probe_random_feasible",
    "probe_unique_passes",
    "f_gap_steps",
]
INTERVAL_COLUMNS = POINT_COLUMNS + [
    "alpha",
    "lower_kwh",
    "upper_kwh",
    "interval_center_kwh",
    "interval_score",
    "coverage",
    "normalized_width",
    "width_kwh",
    "pooled_fallback",
    "under_penalty",
    "over_penalty",
    "wis",
    "wis_nesting_adjusted",
    "median_kwh",
    "f_support_mean",
    "load_shift_ratio",
]


def compact(frame):
    """Arrow strings avoid a Python string allocation for each repeated cell.

    Do not use categorical keys: unobserved group combinations could silently
    change counts or create enormous Cartesian products in legacy aggregators.
    Nullable cohort flags retain their original behavior.
    """
    for column in IDENTIFIERS:
        if column in frame and frame[column].notna().all():
            frame[column] = frame[column].astype("string[pyarrow]")
    return frame


def read_analysis(path, columns=INTERVAL_COLUMNS, filters=None):
    available = set(pq.ParquetFile(path).schema_arrow.names)
    chosen = list(dict.fromkeys(c for c in columns if c in available))
    return compact(pd.read_parquet(path, columns=chosen, filters=filters))


def concatenate_parquet(sources, destination):
    """Preserve all rows/columns without collecting the complete table in RAM."""
    sources = list(map(Path, sources))
    if not sources:
        raise ValueError("No source tables for archival concatenation")
    schemas = [pq.ParquetFile(p).schema_arrow.remove_metadata() for p in sources]
    # Entirely absent metadata may be written as all-null double by pandas.
    # Match full-concat behavior without erasing nonmissing numerical values.
    string_fields = {
        field.name
        for source in schemas
        for field in source
        if pa.types.is_string(field.type) or pa.types.is_large_string(field.type)
    }
    schemas = [
        pa.schema(
            [
                pa.field(field.name, pa.string())
                if field.name in string_fields
                else field
                for field in source
            ]
        )
        for source in schemas
    ]
    schema = pa.unify_schemas(
        schemas,
        promote_options="permissive",
    )
    destination = Path(destination)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    total = 0
    with pq.ParquetWriter(temporary, schema, compression="snappy") as writer:
        for index, path in enumerate(sources):
            for batch in pq.ParquetFile(path).iter_batches(batch_size=32768):
                table = pa.Table.from_batches([batch])
                # A union schema can contain fields absent from this batch
                # (e.g. temporal models do not emit donor probe metadata).
                # Align by name before casting; preserve source row order.
                columns = []
                for field in schema:
                    if field.name not in table.column_names:
                        column = pa.nulls(len(table), type=field.type)
                    else:
                        column = table[field.name]
                        if field.name in string_fields and not (
                            pa.types.is_string(column.type)
                            or pa.types.is_large_string(column.type)
                        ):
                            valid = pc.is_valid(column)
                            if pa.types.is_floating(column.type):
                                valid = pc.and_(valid, pc.invert(pc.is_nan(column)))
                            if pc.any(valid).as_py():
                                raise ValueError(
                                    "Cannot silently convert nonmissing metadata "
                                    f"to string: {field.name}"
                                )
                            column = pa.nulls(len(table), type=field.type)
                        elif column.type != field.type:
                            column = pc.cast(column, field.type, safe=True)
                    columns.append(column)
                table = pa.Table.from_arrays(columns, schema=schema)
                writer.write_table(table)
                total += len(table)
            publish_progress(
                phase="archive result batches", completed=index + 1, total=len(sources)
            )
    if pq.ParquetFile(temporary).metadata.num_rows != total:
        raise ValueError("Archival concatenation lost rows")
    temporary.replace(destination)
    return total

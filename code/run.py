"""Run the Paper 1 Honda study from the cleaned source export."""
from pathlib import Path
import os
import sys


def main():
    root = Path(__file__).resolve().parent
    source = str(root / "src")
    os.chdir(root)
    sys.path.insert(0, source)
    os.environ["PYTHONPATH"] = os.pathsep.join((source, str(root)))
    os.environ["ENERGY_GAP_PAPER"] = "donor_imputation"
    from energy_gap.pipeline.study import main as study
    return study()


if __name__ == "__main__":
    raise SystemExit(main())

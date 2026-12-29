"""Lewis County Spatial Skill Sorting & School-Finance Equilibrium Computational Study."""

from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "config" / "study_parameters.yaml"
DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
OUTPUTS_DIR = REPO_ROOT / "outputs"
FIGURES_DIR = REPO_ROOT / "figures"
PAPER_DIR = REPO_ROOT / "paper"

EDU_TIERS = [
    "less_than_hs",
    "hs_diploma",
    "some_college_assoc",
    "bachelors",
    "graduate",
]
EDU_YEARS = [10.0, 12.0, 13.5, 16.0, 18.5]


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Load the master YAML study parameters."""
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def ensure_dirs() -> None:
    """Ensure all project output directories exist."""
    for d in (DATA_RAW_DIR, DATA_PROCESSED_DIR, OUTPUTS_DIR, FIGURES_DIR, PAPER_DIR):
        d.mkdir(parents=True, exist_ok=True)

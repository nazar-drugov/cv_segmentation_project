import sys
import torch
from pathlib import Path
from typing import Any

# ── Project paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
THIRD_PARTY:  Path = PROJECT_ROOT / 'third_party' / 'mit_semseg'
MIT_DATA_DIR: Path = THIRD_PARTY / 'data'
DATA_DIR:     Path = PROJECT_ROOT / 'data' / 'ADEChallengeData2016'
CONFIG_DIR:   Path = THIRD_PARTY / 'config'

# ── Make mit_semseg importable ─────────────────────────────────────────────────
if str(THIRD_PARTY) not in sys.path:
    sys.path.insert(0, str(THIRD_PARTY))

# ── CPU/MPS fix for pretrained weight loading ──────────────────────────────────
from mit_semseg.config import cfg
import mit_semseg.models.resnet    as _resnet
import mit_semseg.models.resnext   as _resnext
import mit_semseg.models.mobilenet as _mobilenet
import mit_semseg.models.hrnet     as _hrnet
from mit_semseg.models.utils import load_url as _orig_load_url

def _load_url_cpu(url: str, model_dir: str = './pretrained', map_location: Any = None) -> Any:
    return _orig_load_url(url, model_dir=model_dir, map_location='cpu')

for _mod in [_resnet, _resnext, _mobilenet, _hrnet]:
    _mod.load_url = _load_url_cpu

# ── Constants ──────────────────────────────────────────────────────────────────
DEVICE: str = (
    'cuda' if torch.cuda.is_available() else
    'mps'  if torch.backends.mps.is_available() else
    'cpu'
)
NUM_CLASSES: int = 150




def load_config(config_name: str):
    """
    Purpose:
        Load a named MIT config and fix its dataset paths to point at our data.

    Args:
        config_name: YAML filename without extension,
                     e.g. 'ade20k-resnet50dilated-ppm_deepsup'
    Returns:
        cfg object with all settings populated

    Notes:
        The MIT config files contain paths like './data/training.odgt' which are
        relative to the MIT repo root, not our project. We override them here.
    """

    # Unlock config so we can modify it
    cfg.defrost()

    # Merge the config from {config_name}.yaml file cfg
    cfg.merge_from_file(str(CONFIG_DIR / f'{config_name}.yaml'))

    # Override the dataset paths so they point at our project data
    # The ODGT files list image paths starting with 'ADEChallengeData2016/...',
    # so root_dataset must be the folder *containing* ADEChallengeData2016/.
    cfg.DATASET.root_dataset = str(PROJECT_ROOT / 'data')

    # list_train is a string with a path to a file containing a path to a training img in each line
    cfg.DATASET.list_train   = str(MIT_DATA_DIR / 'training.odgt')

    # list_val is a string with a path to a file containing a path to a training img in each line
    cfg.DATASET.list_val     = str(MIT_DATA_DIR / 'validation.odgt')

    # Lock the config
    cfg.freeze()

    return cfg
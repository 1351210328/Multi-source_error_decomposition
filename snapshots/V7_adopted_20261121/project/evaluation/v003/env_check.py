"""Runtime contract for neural training and scoring."""
from pathlib import Path
import sys
import platform
import hashlib
import torch
import numpy
import scipy
PREFIX=Path('/mnt/sda/ubuntu/anaconda3/envs/genshin').resolve()
if Path(sys.prefix).resolve()!=PREFIX or not Path(torch.__file__).resolve().is_relative_to(PREFIX):
    raise RuntimeError('Use /mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python')
def environment():
    return {'python_executable':sys.executable,'sys_prefix':sys.prefix,'python_version':platform.python_version(),'torch':torch.__version__,'torch_origin':torch.__file__,'cuda_compiled':torch.version.cuda,'numpy':numpy.__version__,'scipy':scipy.__version__}

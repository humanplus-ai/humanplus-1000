import os
from pathlib import Path
import runpy
import utils.io


def local_model(name):
    base = utils.io.CHECKPOINTS if name.startswith('mano/') else Path(os.environ['RUN24']) / 'models'
    path = base / name
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


utils.io.checkpoint = local_model
runpy.run_path(str(Path(os.environ['V8']) / 'src/infer_tested.py'), run_name='__main__')

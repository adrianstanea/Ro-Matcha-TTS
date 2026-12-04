"""research/30 audit CR3: matcha.train_engine exits non-zero unless the run finished, so the queue never treats a
capped or stopped base run as done (and never starts its --after stages)."""

import os
import subprocess
import sys

import pytest

from matcha.train_engine import EXIT_CODES, exit_code
from test_backend import ROOT, TINY, VAL, VARIANTS, _val_rows, _write


def test_exit_code_mapping():
    assert (exit_code("finished"), exit_code("budget"), exit_code("stopped")) == (0, 3, 4)
    assert set(EXIT_CODES) == {"finished", "budget", "stopped"}  # every Engine.fit() result
    with pytest.raises(KeyError):
        exit_code("failed")  # failures raise inside fit(); they never return


@pytest.mark.skipif(not VAL.exists(), reason="round1 manifest not mounted")
def test_stopped_run_exits_4(tmp_path):
    train = tmp_path / "train.jsonl"
    _write(train, _val_rows()[:4])
    overrides = [
        *VARIANTS["round1"], "seed=3", f"data.train_filelist_path={train}", f"data.valid_filelist_path={train}",
        "data.batch_size=2", "data.num_workers=0", *TINY, "engine.max_steps=4", "engine.log_every=1",
        "engine.validation_every=0", f"run_root={tmp_path}", "run_label=run", "engine.mixed_precision=no",
        "engine.stop_after_step=2",
    ]  # fmt: skip
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    env.pop("MLFLOW_TRACKING_URI", None)
    res = subprocess.run(
        [sys.executable, "-m", "matcha.train_engine", *overrides],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800,
    )  # fmt: skip
    assert res.returncode == 4, res.stdout[-3000:] + res.stderr[-4000:]

"""research/30 audit CR3: matcha.train_engine exits non-zero unless the run finished, so the queue never treats a
capped or stopped base run as done (and never starts its --after stages).

Both non-zero codes are checked end to end through ``python -m matcha.train_engine``: exit 4 (stop_after_step) and
exit 3 (GPU budget, audit nit N3). The engine counts no GPU-seconds on CPU, so the budget run accounts wall time as
one GPU, the same way as ``ro_tts_train``'s ``one_gpu`` test fixture, and caps it so the first step uses it up.
"""

import os
import subprocess
import sys

import pytest

from matcha.train_engine import EXIT_CODES, exit_code
from ro_tts_train import read_status
from test_backend import ROOT, TINY, VAL, VARIANTS, _val_rows, _write

# Run matcha.train_engine as __main__ with GPU-time accounting on CPU (Engine._n_gpus -> 1); argv after -c is passed on
BUDGET_RUNNER = (
    "import runpy, sys\n"
    "from ro_tts_train.engine import Engine\n"
    "Engine._n_gpus = lambda self: 1\n"
    "sys.argv = ['matcha.train_engine', *sys.argv[1:]]\n"
    "runpy.run_module('matcha.train_engine', run_name='__main__', alter_sys=True)\n"
)


def test_exit_code_mapping():
    assert (exit_code("finished"), exit_code("budget"), exit_code("stopped")) == (0, 3, 4)
    assert set(EXIT_CODES) == {"finished", "budget", "stopped"}  # every Engine.fit() result
    with pytest.raises(KeyError):
        exit_code("failed")  # failures raise inside fit(); they never return


def _overrides(tmp_path, *extra):
    train = tmp_path / "train.jsonl"
    _write(train, _val_rows()[:4])
    return [
        *VARIANTS["round1"], "seed=3", f"data.train_filelist_path={train}", f"data.valid_filelist_path={train}",
        "data.batch_size=2", "data.num_workers=0", *TINY, "engine.max_steps=4", "engine.log_every=1",
        "engine.validation_every=0", f"run_root={tmp_path}", "run_label=run", "engine.mixed_precision=no", *extra,
    ]  # fmt: skip


def _run(cmd):
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    env.pop("MLFLOW_TRACKING_URI", None)
    return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)


@pytest.mark.skipif(not VAL.exists(), reason="round1 manifest not mounted")
def test_stopped_run_exits_4(tmp_path):
    res = _run([sys.executable, "-m", "matcha.train_engine", *_overrides(tmp_path, "engine.stop_after_step=2")])
    assert res.returncode == 4, res.stdout[-3000:] + res.stderr[-4000:]


@pytest.mark.skipif(not VAL.exists(), reason="round1 manifest not mounted")
def test_budget_run_exits_3(tmp_path):
    res = _run([sys.executable, "-c", BUDGET_RUNNER, *_overrides(tmp_path, "engine.max_gpu_hours=1e-9")])
    assert res.returncode == 3, res.stdout[-3000:] + res.stderr[-4000:]
    status = read_status(tmp_path / "run" / "seed-3")
    assert (status.state, status.reason, status.step) == ("stopped", "budget", 1)  # capped after one step, not done

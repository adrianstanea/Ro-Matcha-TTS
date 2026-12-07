"""The frozen pre-change loader that the A6 T2/T3 tests compare against (tests/a6_frozen/) is the file at the A6 branch
base, byte for byte. Standard library only, so it runs in any environment."""

import hashlib
import shutil
import subprocess
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
# as in tests/a6_support.py (not imported: it needs torch)
PIN = "2368325ee2e04e118d1130fad2e391181b252fd1"
PIN_PATH = "matcha/data/text_mel_datamodule.py"
FROZEN = TESTS / "a6_frozen" / "text_mel_datamodule_2368325.py"
FROZEN_SHA256 = "99eb6ffcc0dc6a2ecf0f004f63734e962002ccdeae1bad784560039298a323ef"


def test_frozen_copy_sha256():
    assert hashlib.sha256(FROZEN.read_bytes()).hexdigest() == FROZEN_SHA256


def test_support_module_pins_the_same_copy():
    text = (TESTS / "a6_support.py").read_text(encoding="utf-8")
    assert f'PIN = "{PIN}"' in text and f'FROZEN_SHA256 = "{FROZEN_SHA256}"' in text and FROZEN.name in text


def _pin_blob() -> bytes | None:
    if shutil.which("git") is None:
        return None
    res = subprocess.run(["git", "-C", str(ROOT), "show", f"{PIN}:{PIN_PATH}"], capture_output=True, check=False)
    return res.stdout if res.returncode == 0 else None


def test_frozen_copy_is_the_blob_at_the_pin():
    blob = _pin_blob()
    if blob is None:
        pytest.skip(f"no git history with {PIN[:7]} here (a git-archive tree); the sha256 test still pins the copy")
    assert blob == FROZEN.read_bytes()

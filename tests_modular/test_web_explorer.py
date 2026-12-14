"""Run the browser demo checks in the existing headless test suite."""
from pathlib import Path
import subprocess
import sys

import pytest


EXPLORER = Path(__file__).resolve().parents[1] / "web" / "explorer"


@pytest.mark.skipif(not EXPLORER.is_dir(), reason="Desktop source packages omit the web demo")
@pytest.mark.parametrize("script", ["check.py", "test_prepare.py"])
def test_web_explorer(script):
    # Use the documented script entry points. Keep local imports such as
    # build.py out of the desktop test process and leave the bundle untouched.
    subprocess.run([sys.executable, script], cwd=EXPLORER, check=True, timeout=60)

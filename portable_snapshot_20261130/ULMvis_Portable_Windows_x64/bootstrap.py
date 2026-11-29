"""Local runtime configuration for the additive ULMvis desktop copy."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
DEPENDENCIES = ROOT / 'dependencies'
sys.path.insert(0, str(DEPENDENCIES))
sys.path.insert(0, str(ROOT / 'src'))
sys.dont_write_bytecode = True


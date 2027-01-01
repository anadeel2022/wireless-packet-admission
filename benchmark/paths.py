from pathlib import Path
import sys
BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
OUT = BASE / 'data'
OUT.mkdir(exist_ok=True)
sys.path.append(str(ROOT / 'code'))

"""Check the distributed files offline with Python 3.12 before rerunning experiments."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
files = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))['sha256']
errors = []
for name, digest in files.items():
    path = root / name
    if not path.is_file():
        errors.append('Missing: ' + name)
    elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        errors.append('Changed: ' + name)
if errors:
    raise SystemExit('\n'.join(errors))
print(f'All {len(files)} listed files match the distributed snapshot.')

"""Read-only source inventory, syntax and content verification."""
from pathlib import Path
import ast,hashlib,json
root=Path(__file__).resolve().parents[1]
manifest=json.loads((root/'源码清单_SHA256.json').read_text(encoding='utf-8'))
for row in manifest['files']:
    path=root/row['path'];data=path.read_bytes()
    assert len(data)==row['bytes'] and hashlib.sha256(data).hexdigest()==row['sha256'],row['path']
    if path.suffix=='.py':ast.parse(data.decode('utf-8-sig'),filename=str(path))
    if path.suffix=='.json':json.loads(data)
assert not any(p.suffix.lower() in ('.mat','.npz','.npy','.dll','.exe','.pyd') for p in root.rglob('*') if p.is_file())
print('PASS: source hashes, Python syntax, JSON, no data/model/runtime binaries')

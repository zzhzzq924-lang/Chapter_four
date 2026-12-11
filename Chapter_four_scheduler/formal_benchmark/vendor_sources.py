"""Freeze the supplied upstream snapshots, without writing in reference projects.

Run once before development; runtime imports the committed, unmodified snapshot.
"""
from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'third_party' / 'f0_sources'


def freeze(reference):
    reference = Path(reference)
    if DEST.exists():
        raise FileExistsError('Source snapshot already exists; do not overwrite provenance')
    DEST.mkdir(parents=True)
    rows = []
    for src, rel in [(p, Path('tianshou') / p.relative_to(reference / 'tianshou-master' / 'tianshou'))
                     for p in (reference / 'tianshou-master' / 'tianshou').rglob('*.py')]:
        target = DEST / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
        rows.append(dict(source=str(src), path=rel.as_posix(), sha256=hashlib.sha256(src.read_bytes()).hexdigest()))
    for src, rel in [(reference / 'tianshou-master' / 'LICENSE', 'TIANSHOU_LICENSE'),
                     (reference / 'tianshou-master' / 'pyproject.toml', 'tianshou_pyproject.toml'),
                     (reference / 'scipy-main' / 'LICENSE.txt', 'SCIPY_LICENSE.txt'),
                     (reference / 'scipy-main' / 'pyproject.toml', 'scipy_pyproject.toml'),
                     (reference / 'scipy-main' / 'scipy' / 'optimize' / '_differentialevolution.py', 'scipy_differentialevolution.py')]:
        shutil.copyfile(src, DEST / rel)
        rows.append(dict(source=str(src), path=rel, sha256=hashlib.sha256(src.read_bytes()).hexdigest()))
    (DEST / 'manifest.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    import sys
    freeze(sys.argv[1])

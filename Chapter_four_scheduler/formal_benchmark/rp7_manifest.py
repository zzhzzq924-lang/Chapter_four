"""Freeze an auditable hash manifest for RP7 outputs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .rp7_data import BASE, OUT, SEEDS


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    files = {}
    for path in sorted(OUT.rglob('*')):
        if path.is_file() and path.name != 'sha_manifest.json':
            files[str(path.relative_to(OUT)).replace('\\', '/')] = digest(path)
    payload = {
        'base_commit': BASE,
        'seeds': list(SEEDS),
        'test_access_completed_after_selection': True,
        'files': files,
    }
    (OUT / 'sha_manifest.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(json.dumps({'files': len(files), 'base_commit': BASE}))


if __name__ == '__main__':
    main()

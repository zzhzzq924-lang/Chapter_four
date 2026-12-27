"""Verify the archived files and restore any missing files without overwriting."""
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT/'archive/manifest.json').read_text(encoding='utf8'))


def verified(data, checksum):
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError('SHA256 mismatch: ' + checksum)
    return data


def main():
    raw = b''.join(verified((ROOT/'archive'/part).read_bytes(), checksum)
                   for part, checksum in sorted(MANIFEST['parts'].items()))
    verified(raw, MANIFEST['sha256'])
    expected = MANIFEST['files']
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:xz') as archive:
        if sorted(archive.getnames()) != sorted(expected):
            raise ValueError('Unexpected archive member inventory')
        for member in archive:
            name = member.name
            target = ROOT/name
            if (not member.isfile() or '\\' in name or ':' in name or '..' in PurePosixPath(name).parts
                    or not target.resolve().is_relative_to(ROOT)):
                raise ValueError(name)
            data = verified(archive.extractfile(member).read(), expected[name])
            if not target.exists():
                target.parent.mkdir(exist_ok=True, parents=True)
                with target.open('xb') as stream:
                    stream.write(data)
            verified(target.read_bytes(), expected[name])
    final = json.loads((ROOT/'COMPLETED.json').read_text(encoding='utf8'))
    if final['records'] != 96 or final['legal'] != 96 or len(final['files']) != 99:
        raise ValueError('Unexpected receipt')
    for item in final['files']:
        verified((ROOT/item['path']).read_bytes(), item['sha256'])
    gate = json.loads((ROOT/'VERIFIED.json').read_text(encoding='utf8'))
    verified((ROOT/'COMPLETED.json').read_bytes(), gate['completion_sha256'])
    verified((ROOT/'execution.json').read_bytes(), gate['execution_sha256'])
    for name, checksum in gate['aggregate'].items():
        verified((ROOT/name).read_bytes(), checksum)
    if gate['common_records'] != 240 or gate['legal'] != 96:
        raise ValueError('Panel verification mismatch')
    print('Verified',len(expected),'files, 96 schedules, 3 batch tables, 3 panel tables')


if __name__ == '__main__':
    main()


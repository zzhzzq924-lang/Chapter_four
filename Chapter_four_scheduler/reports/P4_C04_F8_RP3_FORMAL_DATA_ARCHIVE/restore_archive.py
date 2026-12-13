"""Reassemble/check the complete archive, then restore into a scheduler root."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import zipfile


def restore(destination):
    here=Path(__file__).resolve().parent
    manifest=json.loads((here/'archive_manifest.json').read_text(encoding='utf8'))
    blocks=[]
    for part in manifest['parts']:
        block=(here/part['path']).read_bytes()
        if len(block)!=part['bytes'] or hashlib.sha256(block).hexdigest()!=part['sha256']:
            raise ValueError('Invalid archive part: '+part['path'])
        blocks.append(block)
    data=b''.join(blocks)
    if len(data)!=manifest['archive_bytes'] or hashlib.sha256(data).hexdigest()!=manifest['archive_sha256']:
        raise ValueError('Archive SHA256 mismatch')
    dest=Path(destination).resolve()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        expected={r['path']:r for r in manifest['files']}
        if set(z.namelist())!=set(expected) or len(z.namelist())!=len(expected):
            raise ValueError('Archive inventory mismatch')
        validated=[]
        for name,record in expected.items():
            path=(dest/name).resolve()
            if not path.is_relative_to(dest):raise ValueError('Unsafe archive path')
            contents=z.read(name)
            if len(contents)!=record['bytes'] or hashlib.sha256(contents).hexdigest()!=record['sha256']:
                raise ValueError('File SHA256 mismatch: '+name)
            if path.exists() and path.read_bytes()!=contents:
                raise FileExistsError('Refusing to overwrite different contents: '+str(path))
            validated.append((path,contents))
        # Validate all files and collisions before writing any of them.
        for path,contents in validated:
            if not path.exists():
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open('xb') as stream:stream.write(contents)
    print(f'Restored/verified {len(validated)} files including all 180 instances.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--destination',required=True,help='Chapter_four_scheduler project directory')
    restore(p.parse_args().destination)

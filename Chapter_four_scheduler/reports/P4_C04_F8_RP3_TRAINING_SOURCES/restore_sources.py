"""Restore verified historical baseline bytes, without running any baseline."""
from pathlib import Path
import argparse,hashlib,io,json,zipfile


def restore(destination):
    here=Path(__file__).resolve().parent;dest=Path(destination).resolve()
    m=json.loads((here/'source_manifest.json').read_text(encoding='utf8'));blocks=[]
    for part in m['parts']:
        b=(here/part['path']).read_bytes()
        if len(b)!=part['bytes'] or hashlib.sha256(b).hexdigest()!=part['sha256']:raise ValueError('Part mismatch')
        blocks.append(b)
    data=b''.join(blocks)
    if hashlib.sha256(data).hexdigest()!=m['archive_sha256']:raise ValueError('ZIP SHA mismatch')
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if set(z.namelist())!=set(m['files']):raise ValueError('Inventory mismatch')
        items=[]
        for rel,digest in m['files'].items():
            p=(dest/rel).resolve();b=z.read(rel)
            if not p.is_relative_to(dest) or hashlib.sha256(b).hexdigest()!=digest:raise ValueError('File mismatch')
            if p.exists() and p.read_bytes()!=b:raise FileExistsError(p)
            items.append((p,b))
        for p,b in items:
            if not p.exists():
                p.parent.mkdir(parents=True,exist_ok=True)
                with p.open('xb') as f:f.write(b)
    print('Historical source files restored/verified:',len(items))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--destination',required=True);restore(p.parse_args().destination)

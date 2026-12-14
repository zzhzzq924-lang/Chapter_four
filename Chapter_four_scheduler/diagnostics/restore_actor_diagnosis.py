"""Restore the full frozen-diagnosis evidence, verifying all SHA256 digests."""
from pathlib import Path
import argparse,hashlib,json,tempfile,zipfile,shutil


def digest(stream):
    h=hashlib.sha256()
    for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()


def restore(destination):
    root=Path(__file__).resolve().parents[1]
    archive=root/'reports/P4_C04_F8_ACTOR_COORDINATION_ARCHIVE'
    m=json.loads((archive/'archive_manifest.json').read_text(encoding='utf8'))
    destination=Path(destination).resolve()
    with tempfile.TemporaryFile() as tmp:
        for row in m['parts']:
            p=(archive/row['path']).resolve()
            if p.parent!=archive.resolve():raise ValueError('Unsafe archive-part path')
            data=p.read_bytes()
            if len(data)!=row['bytes'] or hashlib.sha256(data).hexdigest()!=row['sha256']:
                raise ValueError('Archive part SHA mismatch')
            tmp.write(data)
        if tmp.tell()!=m['archive_bytes']:raise ValueError('Archive byte count mismatch')
        tmp.seek(0)
        if digest(tmp)!=m['archive_sha256']:raise ValueError('Archive SHA mismatch')
        tmp.seek(0)
        with zipfile.ZipFile(tmp) as z:
            expected={r['path']:r for r in m['files']}
            if len(z.namelist())!=len(expected) or set(z.namelist())!=set(expected):raise ValueError('Archive inventory mismatch')
            for name,row in expected.items():
                target=(destination/name).resolve()
                if not target.is_relative_to(destination):raise ValueError('Unsafe extraction path')
                with z.open(name) as stream:
                    if digest(stream)!=row['sha256'] or z.getinfo(name).file_size!=row['bytes']:raise ValueError('Member SHA mismatch')
                if target.exists():
                    with target.open('rb') as stream:
                        if digest(stream)!=row['sha256']:raise FileExistsError('Different existing file: '+str(target))
            for name in expected:
                target=(destination/name).resolve()
                if not target.exists():
                    target.parent.mkdir(parents=True,exist_ok=True)
                    with z.open(name) as src,target.open('xb') as dst:shutil.copyfileobj(src,dst)
    print(f'Restored/verified {len(expected)} evidence files.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--destination',required=True);restore(p.parse_args().destination)

"""Stream-check and restore the complete RP3 training archive, including raw trajectories."""
from pathlib import Path
import argparse,hashlib,json,shutil,tempfile,zipfile,gzip


def digest(stream):
    h=hashlib.sha256()
    for b in iter(lambda:stream.read(1048576),b''):h.update(b)
    return h.hexdigest()


def restore(destination):
    here=Path(__file__).resolve().parent;dest=Path(destination).resolve()
    raw=here/'archive_manifest.json'
    if raw.exists():m=json.loads(raw.read_text(encoding='utf8'))
    else:
        with gzip.open(here/'archive_manifest.json.gz','rt',encoding='utf8') as stream:m=json.load(stream)
    with tempfile.TemporaryFile() as archive:
        for row in m['parts']:
            block=(here/row['path']).read_bytes()
            if len(block)!=row['bytes'] or hashlib.sha256(block).hexdigest()!=row['sha256']:raise ValueError('Part mismatch')
            archive.write(block)
        if archive.tell()!=m['archive_bytes']:raise ValueError('Archive size mismatch')
        archive.seek(0)
        if digest(archive)!=m['archive_sha256']:raise ValueError('Archive SHA mismatch')
        archive.seek(0)
        with zipfile.ZipFile(archive) as z:
            expected={r['path']:r for r in m['files']}
            if len(z.namelist())!=len(expected) or set(z.namelist())!=set(expected):raise ValueError('Inventory mismatch')
            for name,row in expected.items():
                target=(dest/name).resolve()
                if not target.is_relative_to(dest):raise ValueError('Unsafe path')
                with z.open(name) as f:
                    if digest(f)!=row['sha256'] or z.getinfo(name).file_size!=row['bytes']:raise ValueError('File SHA mismatch')
                if target.exists():
                    with target.open('rb') as f:
                        if digest(f)!=row['sha256']:raise FileExistsError('Different existing file: '+str(target))
            for name in expected:
                target=(dest/name).resolve()
                if not target.exists():
                    target.parent.mkdir(parents=True,exist_ok=True)
                    with z.open(name) as src,target.open('xb') as dst:shutil.copyfileobj(src,dst,1048576)
    print(f'Restored/verified {len(expected)} files with exact SHA256.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--destination',required=True);restore(p.parse_args().destination)

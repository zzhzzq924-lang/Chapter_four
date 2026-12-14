"""Lossless independent delivery of the frozen results and their exact inputs."""
from pathlib import Path
import argparse,gzip,hashlib,json,tempfile,zipfile
from .run_final_seven_f9 import OUT,ROOT,F9,F2,read,prepare,verify_completed
from .unified import sha256
ARCHIVE=ROOT/'reports/P4_C04_FINAL_SEVEN_F9_ARCHIVE'

def package():
    verify_completed();p=prepare()
    if read(OUT/'FORMAL_SEVEN_COMPLETED.json')['seven_records']!=168:raise ValueError('Incomplete evaluation')
    files={x for x in OUT.rglob('*') if x.is_file()}
    files.update(F9/r['path'] for r in p['tests'])
    files.update(F2/r['path'] for r in p['models'])
    files.update(ROOT/r['path'] for r in p['f4models'])
    files.update(ROOT/r['path'] for r in p['reused'])
    files.update([F2/'selection.json',F2/'best_sha256.csv',F9/'protocol.json',F9/'acceptance.json'])
    files=sorted(files);ARCHIVE.mkdir(exist_ok=True)
    inventory=[dict(path=x.relative_to(ROOT).as_posix(),sha256=sha256(x),bytes=x.stat().st_size) for x in files]
    with tempfile.TemporaryFile() as stream:
        with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
            for x in files:z.write(x,x.relative_to(ROOT).as_posix())
        stream.seek(0);h=hashlib.sha256();parts=[];size=0
        while block:=stream.read(200000):
            h.update(block);size+=len(block);path=ARCHIVE/f'final_seven.zip.part{len(parts)+1:04d}';path.write_bytes(block)
            parts.append(dict(path=path.name,bytes=len(block),sha256=sha256(path)))
    with gzip.open(ARCHIVE/'manifest.json.gz','wt',encoding='utf8') as f:json.dump(dict(parts=parts,archive_sha256=h.hexdigest(),archive_bytes=size,files=inventory),f,ensure_ascii=False)
    print(dict(files=len(files),parts=len(parts),bytes=size))

def restore(destination):
    dest=Path(destination).resolve()
    with gzip.open(ARCHIVE/'manifest.json.gz','rt',encoding='utf8') as f:m=json.load(f)
    with tempfile.TemporaryFile() as stream:
        for r in m['parts']:
            path=(ARCHIVE/r['path']).resolve()
            if path.parent!=ARCHIVE.resolve() or sha256(path)!=r['sha256']:raise ValueError('Part mismatch')
            stream.write(path.read_bytes())
        if stream.tell()!=m['archive_bytes']:raise ValueError('Size mismatch')
        stream.seek(0);h=hashlib.sha256()
        for b in iter(lambda:stream.read(1048576),b''):h.update(b)
        if h.hexdigest()!=m['archive_sha256']:raise ValueError('Archive SHA mismatch')
        stream.seek(0)
        with zipfile.ZipFile(stream) as z:
            if len(z.namelist())!=len(m['files']) or set(z.namelist())!={r['path'] for r in m['files']}:raise ValueError('Inventory mismatch')
            for r in m['files']:
                path=(dest/r['path']).resolve()
                if not path.is_relative_to(dest):raise ValueError('Unsafe path')
                data=z.read(r['path'])
                if len(data)!=r['bytes'] or hashlib.sha256(data).hexdigest()!=r['sha256']:raise ValueError('Member SHA mismatch')
                if path.exists() and sha256(path)!=r['sha256']:raise FileExistsError(path)
            for r in m['files']:
                path=dest/r['path']
                if not path.exists():path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(z.read(r['path']))
    print('Restored/verified',len(m['files']),'files')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--package',action='store_true');p.add_argument('--restore');a=p.parse_args()
    if a.restore:restore(a.restore)
    elif a.package:package()

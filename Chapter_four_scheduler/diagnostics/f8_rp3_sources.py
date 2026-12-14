"""Archive exact historical source bytes used by RP3; never rerun algorithms."""
import json,zipfile,hashlib
from formal_benchmark.f8_rp3_pipeline import ROOT,OUT,OLD,read
from formal_benchmark.f7_data import write
from formal_benchmark.unified import sha256
from formal_benchmark.f7_report import f6


def main():
    paths={}
    receipt=read(OUT/'evaluation_complete.json')
    for rel in receipt['case_hashes']:
        row=f6.read(OUT/rel)
        if 'source_path' in row:
            path=ROOT/row['source_path']
            if sha256(path)!=row['source_sha']:raise ValueError('Historical source changed')
            paths[row['source_path']]=row['source_sha']
    old=read(OLD/'evaluation_complete.json')
    for rel,digest in old['case_hashes'].items():
        path=OLD/rel
        if sha256(path)!=digest:raise ValueError('Original F8 source changed')
        paths[path.relative_to(ROOT).as_posix()]=digest
    for path in (OLD/'evaluation_complete.json',OLD/'protocol.json'):
        paths[path.relative_to(ROOT).as_posix()]=sha256(path)
    dest=ROOT/'reports/P4_C04_F8_RP3_TRAINING_SOURCES';dest.mkdir(exist_ok=False)
    archive=dest/'historical_sources.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for rel in sorted(paths):z.write(ROOT/rel,rel)
    parts=[]
    with archive.open('rb') as f:
        for i,b in enumerate(iter(lambda:f.read(200000),b'')):
            p=dest/f'historical_sources.zip.part{i:03d}';p.write_bytes(b)
            parts.append(dict(path=p.name,bytes=len(b),sha256=sha256(p)))
    write(dest/'source_manifest.json',dict(pr32_commit='9ed74f15cd9b58f1c89c970ed6b0f415b62e9234',
        archive_sha256=sha256(archive),parts=parts,files=paths,source='Exact cached historical bytes verified against frozen receipts; no regeneration'))
    print(json.dumps(dict(files=len(paths),parts=len(parts),archive_bytes=archive.stat().st_size)),flush=True)


if __name__=='__main__':main()

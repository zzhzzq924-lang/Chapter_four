"""Package per-episode gzip logs losslessly; keep local originals unchanged."""
from pathlib import Path
import hashlib,json,zipfile

OUT=Path(__file__).resolve().parents[1]
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    for seed in ('20268411','20268413'):
        if not (OUT/'upper'/seed/'complete.json').exists():raise RuntimeError('Finish formal training first')
    archives=[];members=[];destination=OUT/'archives';destination.mkdir(exist_ok=True)
    for layer in ('lower','upper'):
        for seed in ('20268411','20268413'):
            source=OUT/layer/seed/'episodes';files=sorted(source.glob('*.json.gz'))
            chunks=[];chunk=[];size=0
            for p in files:
                if chunk and size+p.stat().st_size>1500000:chunks.append(chunk);chunk=[];size=0
                chunk.append(p);size+=p.stat().st_size
            if chunk:chunks.append(chunk)
            for index,chunk in enumerate(chunks,1):
                archive=destination/f'{layer}_{seed}_episodes_{index:03d}.zip'
                with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_STORED) as z:
                    for p in chunk:
                        rel=p.relative_to(OUT).as_posix();z.write(p,rel)
                        members.append(dict(path=rel,sha256=digest(p),bytes=p.stat().st_size,archive=archive.name))
                archives.append(dict(path=archive.relative_to(OUT).as_posix(),sha256=digest(archive),members=len(chunk)))
    manifest=dict(format='F7-lossless-episode-archive-v1',archives=archives,members=members,
                  episode_files=len(members),local_originals_retained=True)
    (OUT/'delivery_archives.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(archives=len(archives),episode_files=len(members))))

if __name__=='__main__':main()

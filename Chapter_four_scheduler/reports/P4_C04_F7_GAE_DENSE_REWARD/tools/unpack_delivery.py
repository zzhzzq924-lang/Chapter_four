"""Restore and verify all archived episode logs inside this result directory."""
from pathlib import Path
import hashlib,json,zipfile

OUT=Path(__file__).resolve().parents[1]
def digest(data):return hashlib.sha256(data).hexdigest()

def main():
    manifest=json.loads((OUT/'delivery_archives.json').read_text(encoding='utf8'))
    expected={r['path']:r for r in manifest['members']}
    for row in manifest['archives']:
        archive=OUT/row['path']
        if digest(archive.read_bytes())!=row['sha256']:raise ValueError('Archive checksum mismatch')
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                target=(OUT/name).resolve()
                if name not in expected or not target.is_relative_to(OUT.resolve()):raise ValueError('Unexpected archive path')
                data=z.read(name)
                if digest(data)!=expected[name]['sha256']:raise ValueError('Episode checksum mismatch')
                if target.exists() and digest(target.read_bytes())==expected[name]['sha256']:continue
                target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    print('Verified/restored',len(expected),'original episode logs')

if __name__=='__main__':main()

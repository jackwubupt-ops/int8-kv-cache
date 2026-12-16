"""Build the offline experiment zipapps with stable paths and timestamps."""
import argparse
import ast
import hashlib
import json
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def build(name,dest,verify=True):
    manifest=json.loads((ROOT/'results/source_hashes.json').read_text())
    if name not in manifest:
        raise ValueError('Unknown experiment')
    src=ROOT/'src'/name
    files=sorted(f for f in src.iterdir() if f.suffix in ('.py','.md','.json'))
    digests={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    if verify and manifest[name]['files']!=digests:
        raise ValueError('Snapshot differs. Use --modified for intentional edits.')
    for f in files:
        if f.suffix=='.py':
            ast.parse(f.read_text(encoding='utf-8'),filename=f.name,feature_version=(3,10))
        if f.suffix=='.json':
            json.loads(f.read_bytes())
    dest.mkdir(parents=True,exist_ok=True)
    target=dest/(name+'_7b.zip')
    with zipfile.ZipFile(target,'w') as z:
        for f in files:
            z.writestr(zipfile.ZipInfo(f.name,(2026,12,16,0,0,0)),f.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(target) as z:
        if z.testzip() or '__main__.py' not in z.namelist():
            raise ValueError('Invalid archive')
    return target

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('experiment',nargs='?',default='exp21')
    ap.add_argument('--out',type=Path,default=ROOT/'dist')
    ap.add_argument('--modified',action='store_true')
    a=ap.parse_args()
    names=sorted(p.name for p in (ROOT/'src').glob('exp*')) if a.experiment=='all' else [a.experiment]
    for n in names:
        print(build(n,a.out,not a.modified))

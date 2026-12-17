"""Retrieve one pinned, public natural-gap mesh. Write only to a fresh folder."""
from pathlib import Path
import json,sys
from acquire import download
from repair import FILES
def one(seg,dest):
    if dest.exists() or dest.suffix!='.tifxyz':
        raise ValueError('Choose a fresh .tifxyz path')
    paths=json.loads(Path('cohort.json').read_text())
    path,=[p for p in paths['development']+paths['confirmation'] if Path(p).name[:14]==seg]
    sizes=json.loads(Path('sizes.json').read_text())
    hashes=json.loads(Path('inputs.json').read_text())
    chunks={}
    for f in FILES:
        key=path+'/'+f
        chunks[f]=download(key,sizes[key],hashes[key])[0]
    dest.mkdir()
    for f,chunk in chunks.items():(dest/f).write_bytes(chunk)
if __name__=='__main__':
    one(sys.argv[1],Path(sys.argv[2]))

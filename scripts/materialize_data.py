"""Expand exact frozen training inputs inside data/processed, with hash checks."""
from pathlib import Path
import argparse,gzip,hashlib,json

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset');p.add_argument('--seed',type=int);args=p.parse_args()
    hashes=json.loads((ROOT/'data/frozen_uncompressed_sha256.json').read_text());count=0
    for relative,expected in hashes.items():
        parts=Path(relative).parts
        if args.dataset and parts[2]!=args.dataset:continue
        if args.seed is not None and parts[3]!=f'seed_{args.seed}':continue
        source=ROOT/(relative+'.gz');target=(ROOT/'data/processed'/Path(*parts[2:])).resolve()
        if not target.is_relative_to((ROOT/'data/processed').resolve()):raise RuntimeError('Invalid data path')
        payload=gzip.decompress(source.read_bytes())
        if hashlib.sha256(payload).hexdigest()!=expected:raise RuntimeError('Frozen input hash mismatch')
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest()==expected:count+=1;continue
        temp=target.with_suffix(target.suffix+'.tmp');temp.write_bytes(payload);temp.replace(target);count+=1
    if not count:raise RuntimeError('No frozen inputs matched the requested dataset/seed')
    print(json.dumps({'verified_inputs':count,'output':'data/processed'}))

if __name__=='__main__':main()

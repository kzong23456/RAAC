"""Fetch small pinned upstream sources with timeouts, hashes and atomic resume."""
from pathlib import Path
import argparse,hashlib,json,os,time,urllib.request

ROOT=Path(__file__).resolve().parents[1]

def sha(data):return hashlib.sha256(data).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timeout',type=float,default=30)
    parser.add_argument('--fail-after',type=int,help=argparse.SUPPRESS)
    args=parser.parse_args()
    specs=json.loads((ROOT/'configs/upstream.json').read_text())
    downloaded=0
    for name,spec in specs.items():
        repo=spec['repository'].removeprefix('https://github.com/')
        for relative,expected in spec['files'].items():
            target=(ROOT/'vendor'/name/relative).resolve()
            if not target.is_relative_to((ROOT/'vendor').resolve()):raise RuntimeError('Invalid upstream path')
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists() and sha(target.read_bytes())==expected:continue
            url=f'https://raw.githubusercontent.com/{repo}/{spec["revision"]}/{relative}'
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(url,timeout=args.timeout) as response:data=response.read(2_000_001)
                    if len(data)>2_000_000 or sha(data)!=expected:raise RuntimeError('Upstream content hash mismatch: '+relative)
                    temporary=target.with_suffix(target.suffix+'.part');temporary.write_bytes(data);temporary.replace(target)
                    downloaded+=1
                    if args.fail_after==downloaded:raise InterruptedError('Injected failure after atomic download')
                    break
                except InterruptedError:raise
                except Exception:
                    if attempt==2:raise
                    time.sleep(attempt+1)
    # CPU support only: CUDA behavior and numerical operations are unchanged.
    target=ROOT/'vendor/ACANet/clsar/main.py'
    old='        torch.cuda.set_device(gpuid)'
    new='        if torch.cuda.is_available():\n            torch.cuda.set_device(gpuid)'
    text=target.read_text(encoding='utf8')
    if old not in text:raise RuntimeError('CPU compatibility patch did not match the pinned source')
    target.write_text(text.replace(old,new),encoding='utf8',newline='\n')
    print(json.dumps({'projects':len(specs),'downloaded':downloaded,'verified':True,'cpu_compatibility_patch':True}))

if __name__=='__main__':main()

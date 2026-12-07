"""Extend the archived spectral, asymptotic and threshold rows in their physical coordinates."""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from global_spectrum import R
from nested_smearing import columns
from split_asymptotic import edges, init as init_ray, ray
from split_spectrum import SplitFields
from split_threshold import strip
from split_pack import load, put


def init(level, order):
    global fields
    fields = SplitFields(level, order, full_window_only=True)


def lift(task):
    path, out = task
    desc = json.loads(path.read_text())
    old = np.load(path.with_suffix('.npy'))
    if not desc:
        return
    energies={v for v,ell,s in desc}
    if len(energies)!=1 or len(desc)!=len(old):
        raise ValueError(f'incompatible legacy row layout in {path}')
    v=R(desc[0][0])
    ns=sorted({ell//2 for _,ell,_ in desc})
    wave=dict(zip(ns,fields.rows(v,ns)))
    extended=np.zeros((len(desc),len(fields.keys)))
    previous=old.shape[1]
    if previous!=len(columns(7)):
        raise ValueError(f'unexpected width in {path}')
    extended[:,:previous]=old
    for j,(_,ell,sign) in enumerate(desc):
        a,b,scale=wave[ell//2]
        add=bool(sign and v!=1 and ell//2<=fields.level)
        extended[j,previous:]=[float(u+sign*16*t/scale) if add else float(u) for t,u in zip(a[previous:],b[previous:])]
    np.save(out/path.with_suffix('.npy').name,extended)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    p.add_argument('kind',choices=['guards','edges','strip'])
    p.add_argument('--level',type=int,required=True)
    p.add_argument('--workers',type=int,default=32)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True)
    if args.kind=='guards':
        for name,order in [('guards-v2-packed',88),('audit-guards',128)]:
            out=args.out/name
            out.mkdir()
            jobs=[(p,out) for p in sorted((args.root/name).glob('*.meta'))]
            assert jobs
            with Pool(args.workers,init,(args.level,order)) as pool:
                for _ in pool.imap_unordered(lift,jobs):pass
    elif args.kind=='edges':
        out=args.out/'edge-fit';out.mkdir()
        meta=json.loads((args.root/'edge-fit/done').read_text())
        rows,_=edges(args.level)
        np.save(out/'00000.npy',np.array(rows,dtype=float))
        with Pool(args.workers,init_ray,(meta['order'],args.level,True)) as pool:
            for _ in pool.imap_unordered(ray,[(out,j,k) for j,k in enumerate(meta['kappa'])]):pass
    else:
        old=load(args.root/'threshold-strip.json.gz')
        by_spin={r['ell']:r for r in old}
        assert len(by_spin)==len(old) and max(by_spin)==2048
        rows=strip(1024,args.level,'1e-6',16)
        d=len(columns(7))
        for row in rows:
            for k in ('mid','rad'):
                row[k][:d]=by_spin[row['ell']][k]
        put(args.out/'threshold-strip.json.gz',rows)
    (args.out/(args.kind+'.done')).write_text(str(args.level))


if __name__=='__main__':
    main()

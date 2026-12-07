"""Screen an independent point bank for large negative pockets in saved witnesses."""
import argparse
import json
from pathlib import Path
import numpy as np
from ladder_quadrature import Coordinates
from ladder_cones import payoff

def probe(folder,path):
    p=folder/'packed'
    manifest=json.loads((p/'manifest.json').read_text())
    witness=json.loads(path.read_text())
    c=Coordinates(witness['N'],witness['side'],manifest)
    coeff=np.zeros(len(manifest['indices']))
    coeff[c.where]=[float(witness['coefficients'][i]) for i in c.ids]
    get=lambda name:np.load(p/(name+'.npy'),mmap_mode='r')
    b=get('b')@coeff
    a=np.zeros(b.shape);ac=get('a')@coeff;a[:,:ac.shape[1]]=ac
    high=get('high');lg=get('logs');vs=get('vs')
    regular=payoff(a[~high],b[~high]).sum()
    hit=high & (b<0)
    loc=None
    if hit.any():
        i,j=np.nonzero(hit)
        logcost=(np.log(-2*b[i,j])+lg[i,j])/np.log(10)
        k=np.argmax(logcost)
        loc=dict(v=float(vs[i[k]]),ell=int(2*j[k]),log10_cost=float(logcost[k]),negative_nodes=len(i))
    return dict(witness=path.parent.name,moderate_payoff=float(regular),bad_high=loc)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('files',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps([probe(a.folder,path) for path in a.files],indent=2))

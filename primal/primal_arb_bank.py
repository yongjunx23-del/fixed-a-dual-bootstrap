"""Build reusable 256-bit finite-wave and crossed-channel tail moment banks."""
import argparse
import gzip
import json
import os
from functools import lru_cache
from pathlib import Path
from multiprocessing import Pool

from flint import arb as R, acb, arb_mat, ctx

ctx.prec=256
PREFIX=[R(1),R(1)/3,R(3),R(1)/9,R(9),R(1)/27,R(27),R(1)/81]


def dec(x):
    if not x.is_finite(): raise ArithmeticError('nonfinite quadrature entry')
    return x.mid().str(77,radius=False)


def modes(q,sc):
    prefix=1
    out=[]
    for a in sc:
        b=a/(a+q)
        out.append((b*prefix).mid())
        prefix=(prefix*(2*b-1)).mid()
    return out


def nodes(n,shift=None):
    if shift is None:
        return [(R.pi()*k/(2*n)).tan()**2 for k in range(1,n)]+[
                R(10)**(-9+R(38)*k/n) for k in range(n//2+1)]
    return [(R.pi()*(k+shift)/(2*n)).tan()**2 for k in range(n)]+[
                R(10)**(-9+R(38)*(k+shift)/n) for k in range(n//2)]


def transfers(audit):
    if audit: return [R('0.27'),R('1.79'),R('3.96'),4-R('1e-6')]
    return [R('0.1'),R(1),R(2),R(3),R('3.9'),R('3.999'),4-R('1e-5'),4-R('1e-7')]


@lru_cache(None)
def quadrature(n):
    return [R.legendre_p_root(n,k,weight=True) for k in range(n)]


def q_values(t,eta,lmax):
    z=1+2*t
    u=(-eta).exp()
    q=[(2*u.atanh()).mid()]
    factor=R(2)
    for l in range(1,lmax+1):
        factor=(factor*2*l/(2*l+1)).mid()
        if l*eta < 24:
            value=z*q[0]-1 if l==1 else ((2*l-1)*z*q[-1]-(l-1)*q[-2])/l
        else:
            value=factor*u**(l+1)*(u*u).hypgeom_2f1(R(1)/2,l+1,R(l)+R(3)/2)
        q.append(value.mid())
    return q


def p_values(z,lmax):
    v=[R(1),z]
    for l in range(2,lmax+1):
        v.append((((2*l-1)*z*v[-1]-(l-1)*v[-2])/l).mid())
    return v


def compute(p,D,L,order,ts,cutoffs):
    sc=(PREFIX+[R(1)]*D)[:D]
    pairs=[(i,j) for i in range(D) for j in range(i,D) if i+j+2<=D]
    bs=modes(acb(0,-p.sqrt()),sc)
    hfac=[(2*(R('1.5')/p).sqrt().asinh()*l).exp() for l in range(0,L+1,2)]
    zs=[1+3*t/(4*p) for t in ts]; leg=[p_values(z,L+1) for z in zs]
    nl=len(hfac); nt=len(ts)*len(cutoffs)
    J=arb_mat(nl,D+len(pairs)+1); H=arb_mat(nt,D)
    lo=R(-82);hi=82+max(R(4),((1+p).log()/2).mid()); panels=int(float((hi-lo)/2))+1
    width=(hi-lo)/panels
    for panel in range(panels):
        kernels=[]; tails=[]; vals=[]; discs=[]
        for node,w in quadrature(order):
            x=(lo+width*(panel+(1+node)/2)).exp()
            t=(R('1.5')+x*x)/p; zp=1+2*t
            eta=2*t.sqrt().asinh(); q=q_values(t,eta,L+1)
            weight=4*width*w*x*x/(R.pi()*p)
            kernels.append([weight*q[l]*hfac[l//2] for l in range(0,L+1,2)])
            tails.append([weight*(c+1)*(z*pol[c+1]*q[c]-zp*pol[c]*q[c+1])/
                          ((2*(R('1.5')+x*x)-3*tr/4)/p*(zp+z))
                          for c in cutoffs for z,pol,tr in zip(zs,leg,ts)])
            disc=[a.imag for a in modes(acb(0,-x),sc)]
            other=modes((3+p+x*x).sqrt(),sc)
            vals.append(disc+[(disc[i]*other[j]+disc[j]*other[i])/2 for i,j in pairs]+[1/x])
            discs.append(disc)
        J+=arb_mat(kernels).transpose()*arb_mat(vals)
        H+=arb_mat(tails).transpose()*arb_mat(discs)
    # Compact storage: single crossed moments, crossed pair real parts and tail moments.
    return dict(p=dec(p),D=D,L=L,ts=[dec(t) for t in ts],cutoffs=cutoffs,
                J=[[dec(J[i,j]) for j in range(J.ncols())] for i in range(nl)],
                H=[[dec(H[i,j]) for j in range(D)] for i in range(nt)])


def task(arg):
    idx,p,D,L,order,folder,audit,cutoffs=arg
    out=Path(folder)/f'{idx:04d}.json.gz'
    if out.exists(): return
    record=compute(R(p),D,L,order,transfers(audit),cutoffs)
    tmp=out.with_suffix('.tmp')
    with gzip.open(tmp,'wt',compresslevel=2) as f:json.dump(record,f,separators=(',',':'))
    tmp.replace(out)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--n',type=int,default=200);a.add_argument('--D',type=int,default=40)
    a.add_argument('--L',type=int,default=40);a.add_argument('--order',type=int,default=28)
    a.add_argument('--audit',action='store_true');a.add_argument('--folder',required=True);a.add_argument('--workers',type=int,default=16)
    a.add_argument('--cutoffs',type=int,nargs='+',default=[40]);args=a.parse_args()
    points=nodes(args.n,R('.37123') if args.audit else None)
    Path(args.folder).mkdir(exist_ok=True)
    with Pool(args.workers,maxtasksperchild=1) as pool:
        list(pool.imap_unordered(task,[(i,dec(p),args.D,args.L,args.order,args.folder,args.audit,args.cutoffs) for i,p in enumerate(points)]))

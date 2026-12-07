"""Exchange pointwise disk-support planes and dangerous total-spectrum inequalities."""
import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits
from global_spectrum import R, al, au, s0, dec
from nested_smearing import columns
from optimize import Model
from split_solve import uv_allowance
from split_pack import load


class Coordinates:
    def __init__(self,level,side,bank):
        self.all=columns(level)
        self.ids=[i for i,(f,p,k,j) in enumerate(self.all) if f!='cap_W' and not(f=='panel_W' and p>=3)]
        self.keys=[self.all[i] for i in self.ids]
        pos={k:i for i,k in enumerate(bank['indices'])}
        self.where=[pos[i] for i in self.ids]
        self.null=self.keys.index(('global_Lambda',0,0,0))
        self.free=[i for i in range(len(self.keys)) if i not in (0,self.null)]
        self.units=np.array([1. if name.endswith('_W') else 1000. for name,*_ in self.keys])
        self.mass=np.array([int(f.endswith('_W') and k==j==0) for f,p,k,j in self.keys])
        x=(2*(5*s0/3)-al-au)/(au-al)
        q=[((x+1)/(x-1)).log()/2];q.append(x*q[0]-1)
        for k in range(1,level):q.append(((2*k+1)*x*q[-1]-k*q[-2])/(k+1))
        self.edge=[(-1)**j*q[k]/q[0] if f=='global_Lambda' else R(0) for f,p,k,j in self.keys]
        self.side=side
        self.G=np.eye(len(self.keys))[:,self.free]*self.units[self.free]
        self.G[0]=-self.mass[self.free]*self.units[self.free]
        self.G[self.null]=-np.array(list(map(float,self.edge)))[self.free]*self.units[self.free]
        self.box=np.array([40 if self.keys[i][0].endswith('_W') else 2000 for i in self.free])
        self.fee=np.array(list(map(float,uv_allowance(self.keys))))
    def physical(self,u):
        c=self.G@u;c[0]+=self.side;return c
    def freeze(self,x):
        c=[R(0)]*len(self.keys)
        for k,i in enumerate(self.free):c[i]=R(str(x[k]))*int(self.units[i])
        c[0]=self.side-sum(c[i] for i in self.free if self.mass[i])
        c[self.null]=-sum(self.edge[i]*c[i] for i in self.free)
        full=['0']*len(self.all)
        for i,v in zip(self.ids,c):full[i]=dec(v)
        return full


def normalize(a,units):
    s=np.max(np.abs(a)*units,axis=1); keep=s>1e-90
    return a[keep]/s[keep,None]


class Integral:
    def __init__(self,folder,coord,robust=True):
        get=lambda k:np.load(folder/(k+'.npy'),mmap_mode='r')
        bins=get('vs'); high=get('high'); logs=get('logs'); bn=get('b'); aa=get('a')
        M,L,D=bn.shape
        self.guard=[];self.a=[];self.b=[];self.groups=[]
        # Each cut bounds a subtotal on a group of neighboring energies and spins.
        for n in range(L):
            a=aa[:,n,:][:,coord.where].copy() if n<aa.shape[1] else np.zeros((M,len(coord.keys)))
            b=bn[:,n,:][:,coord.where].copy()
            mask=high[:,n]
            gscale=np.maximum(1e-100,np.max(np.abs(b)*coord.units,axis=1))
            if mask.any():
                h=b/gscale[:,None]; ab=a*np.exp(-np.minimum(744,logs[:,n,None]))/gscale[:,None]
                for sg in ([1,-1] if np.any(a[mask]) else [0]):
                    vals=h+sg*1000*ab
                    self.guard.append(vals[mask])
                    if robust:
                        # Interior cubic Hermite controls based on neighboring slopes in log(v-1).
                        # Short stencils suppress negative pockets between nearby positive nodes.
                        t=np.log(np.maximum(bins-1,1e-16)); d=np.diff(t)
                        ok=np.where(mask[:-2]&mask[1:-1]&mask[2:]&(d[:-1]>0)&(d[1:]>0))[0]
                        if len(ok):
                            ratio=(d[:-1]/np.maximum(d[:-1]+d[1:],1e-100))[ok]
                            diff=(vals[ok+2]-vals[ok])/3
                            self.guard.extend([vals[ok+1]-ratio[:,None]*diff,vals[ok+1]+(1-ratio[:,None])*diff])
            if (~mask).any():
                self.a.append(a[~mask]);self.b.append(b[~mask])
                group_energy=np.minimum(23,np.arange(M)*24//M)
                self.groups.append((group_energy*4+min(n,3))[~mask])
        self.guard=np.vstack(self.guard);self.a=np.vstack(self.a);self.b=np.vstack(self.b)
        gs=np.concatenate(self.groups);perm=np.argsort(gs,kind='stable')
        self.a=self.a[perm];self.b=self.b[perm];gs=gs[perm]
        self.starts=np.r_[0,np.flatnonzero(np.diff(gs))+1]
    def planes(self,c):
        a=self.a@c;b=self.b@c;r=np.hypot(a,b)
        u=np.divide(a,r,out=np.zeros_like(a),where=r>0)
        v=np.divide(b,r,out=np.ones_like(b),where=r>0)-1
        pos=b>0;v[pos]=-u[pos]*(a[pos]/(r[pos]+b[pos]))
        grad=np.add.reduceat(u[:,None]*self.a+v[:,None]*self.b,self.starts)
        values=np.add.reduceat(np.where(pos,np.divide(a*a,r+b,out=np.zeros_like(a),where=r+b>0),r-b),self.starts)
        return values,grad


def legacy(root,c):
    mats=[]
    for folder in ['guards-v2-packed','audit-guards','edge-fit']:
        for pp in sorted((root/folder).glob('*.npy')):
            x=np.load(pp,mmap_mode='r')
            mats.append(normalize(x[:,c.ids],c.units))
    data=load(root/'threshold-strip.json.gz')
    mid=np.array([[float(r['mid'][i]) for i in c.ids] for r in data])
    rad=np.array([[float(r['rad'][i]) for i in c.ids] for r in data])
    scale=np.maximum(np.max(abs(mid)*c.units,axis=1),1e-100)
    return np.vstack(mats),mid/scale[:,None],rad/scale[:,None]


def write_lp(out,arr,rhs,obj):
    m=Model(1,len(obj));m.q=[dec(R(str(v))) for v in obj]
    for row,b in zip(arr,rhs):
        m.linear.append((R(str(b)),{int(i):R(str(-row[i])) for i in np.flatnonzero(row)}))
    m.write(out)


def solve(a):
    p=a.folder/'packed';meta=json.loads((p/'manifest.json').read_text())
    c=Coordinates(a.degree,a.side,meta)
    integ=Integral(p,c)
    ext,mid,rad=legacy(a.legacy,c)
    guard=np.vstack([integ.guard,ext]);del integ.guard,ext
    ng=len(integ.starts);nf=len(c.free);width=nf+ng+1
    obj=np.r_[np.zeros(nf),np.ones(ng+1)]
    rows=[];rhs=[];used=set(); tol=1e-5; reserve=2e-7
    def guardcut(row,reserve):
        r=np.zeros(width);r[:nf]=-row@c.G;rows.append(r);rhs.append(float(row[0]*a.side-reserve))
    def support(j,vec):
        r=np.zeros(width);r[:nf]=vec@c.G;r[nf+j]=-1;rows.append(r);rhs.append(float(-vec[0]*a.side))
    # Preserve the search box on the eliminated coefficients as well.
    for i in (0,c.null):
        lim=40 if i==0 else 2e6
        for sign in [-1,1]:
            r=np.zeros(width);r[:nf]=sign*c.G[i]/lim
            rows.append(r);rhs.append(1-sign*(a.side if i==0 else 0)/lim)
    if a.warm:
        prev=json.loads(a.warm.read_text())['coefficients']
        cp=np.array([float(prev[i]) if i<len(prev) else 0 for i in c.ids]);x=cp[c.free]/c.units[c.free]
    else:x=np.zeros(nf)
    t=np.zeros(ng+1)
    a.out.mkdir(exist_ok=False)
    for it in range(1,301):
        cp=c.physical(x); scores=guard@cp; sm=mid@cp-rad@np.abs(cp)
        bad=np.where(scores<reserve-1e-9)[0]
        for i in bad[np.argsort(scores[bad])[:240]]:
            if int(i) not in used:guardcut(guard[i],reserve);used.add(int(i))
        for i in np.argsort(sm)[:24]:
            if sm[i]<2e-8-1e-9:guardcut(mid[i]-rad[i]*np.sign(cp),2e-8)
        vals,grad=integ.planes(cp);fee=c.fee@np.abs(cp)
        for j in np.flatnonzero(vals>t[:ng]+tol/ng):support(j,grad[j])
        if fee>t[-1]+1e-10:support(ng,c.fee*np.sign(cp))
        mismatch=np.maximum(0,vals-t[:ng]).sum()+max(0,fee-t[-1]);total=sum(vals)+fee
        if it==1 or it%5==0 or (not len(bad) and mismatch<tol):
            print(it, 'disk',total,'master',sum(t),'gap',mismatch,'guard',scores.min(),'strip',sm.min(),'rows',len(rows),flush=True)
        if it>1 and scores.min()>=reserve-2e-9 and sm.min()>=2e-8-2e-9 and mismatch<2*tol:
            if a.polish and not locals().get('polished',False):
                arr=np.array(rows);rhs2=list(rhs)
                extra=[];eye=np.eye(width)
                for i,b in enumerate(c.box):
                    extra.extend([eye[i],-eye[i]]);rhs2.extend([b,b])
                for i in range(nf,width):extra.append(-eye[i]);rhs2.append(0)
                arr=np.vstack([arr,extra]);write_lp(a.out/'master.json',arr,rhs2,obj)
                with (a.out/'sdpx.log').open('w') as f:
                    subprocess.run([os.environ['FIXEDA_SOLVER'],str(a.out/'master.json'),'--settings',str(a.settings),'--precision','128','--threads','16','--output',str(a.out/'sdpx.json')],check=True,stdout=f,stderr=f)
                s=json.loads((a.out/'sdpx.json').read_text())
                if s['status'] not in ('Solved','AlmostSolved'):raise RuntimeError(s['status'])
                pt=np.asarray(s['x'],dtype=float);x=pt[:nf];t=pt[nf:];polished=True
                continue
            out=dict(N=a.degree,side=a.side,coefficients=c.freeze(s['x'][:nf] if a.polish else x),point_cost=total,master=sum(t),min_guard=float(min(scores)),min_strip=float(min(sm)),iterations=it,committee=len(used),solver={k:s[k] for k in ['status','primal_residual','dual_residual','objective']} if a.polish else None)
            (a.out/'result.json').write_text(json.dumps(out,indent=2));return
        polished=False
        ret=linprog(obj,A_ub=np.array(rows),b_ub=rhs,bounds=[(-b,b) for b in c.box]+[(0,None)]*(ng+1),method='highs-ipm',options={'ipm_optimality_tolerance':1e-10,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        if not ret.success:raise RuntimeError(ret.message)
        x=ret.x[:nf];t=ret.x[nf:]
    raise RuntimeError('exchange iteration limit')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('folder','legacy','out','settings'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--degree',type=int,required=True);p.add_argument('--side',type=int,choices=(-1,1),required=True)
    p.add_argument('--warm',type=Path);p.add_argument('--polish',action='store_true')
    args=p.parse_args()
    with threadpool_limits(limits=1):solve(args)

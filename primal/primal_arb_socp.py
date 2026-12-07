"""Assemble the standard primal cones from reusable Arb moments and solve with SDPX.rs."""
import argparse
import gzip
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
from flint import arb as R, arb_mat, acb, ctx
from primal_arb_bank import PREFIX, dec, modes, quadrature

ctx.prec=256


class Problem:
    def __init__(self,D,L):
        self.D=D;self.L=L
        self.sc=(PREFIX+[R(1)]*D)[:D]
        self.pairs=[(i,j) for i in range(D) for j in range(i,D) if i+j+2<=D]
        self.n=D+len(self.pairs)+1
        B=modes(R(1),self.sc)
        self.cost=[3*b for b in B]+[3*B[i]*B[j] for i,j in self.pairs]+[R(3)]
        self.slopes=[1/a+sum(2/b for b in self.sc[:i]) for i,a in enumerate(self.sc)]
        self.lin=[];self.offset=[];self.y=[];self.re=[];self.im=[];self.wscale=[]
        self.limits()

    def limits(self):
        D=self.D;n=self.n
        e=[R(0)]*n;e[-1]=R(1)
        d=[(-1)**i*a for i,a in enumerate(self.sc)]
        C=[*d,*([R(0)]*len(self.pairs)),R(1)]
        K=[*([R(0)]*D),*[d[i]*d[j] for i,j in self.pairs],R(0)]
        self.lin.extend([e,[-v for v in e],C]);self.offset.extend([R(0),(R(3)/2).sqrt(),R(0)])
        self.y.append(K);self.re.append([(R(4)/5).sqrt()*v for v in C]);self.im.append([R(0)]*n);self.wscale.append(R(0))
        q=[(R(3)/2).sqrt()]
        for h in range(1,self.L+1):q.append(q[-1]*(h-R(3)/2)/h)
        prefix=[R(1)]+[R(0)]*self.L;co=[]
        for a in self.sc:
            b=[a/(a+q[0])]
            for h in range(1,self.L+1):
                b.append(-sum(q[j]*b[h-j] for j in range(1,h+1))/(a+q[0]))
            co.append([sum(b[j]*prefix[h-j] for j in range(h+1)) for h in range(self.L+1)])
            b=[2*v for v in b];b[0]-=1
            prefix=[sum(b[j]*prefix[h-j] for j in range(h+1)) for h in range(self.L+1)]
        for l in range(2,self.L+1,2):
            self.linear([(self.slopes[i]*co[j][l]+self.slopes[j]*co[i][l])/2 for i,j in self.pairs])

    def linear(self,mid):
        norm=max(abs(x.mid()) for x in mid)
        if norm<=0:raise ArithmeticError('unresolved inequality')
        self.lin.append([R(0)]*self.D+[(x/norm).mid() for x in mid]+[R(0)]);self.offset.append(R(0))

    def impact(self,audit):
        # Leading joint-limit sign, after removing an irrelevant positive factor.
        count=23 if audit else 16
        shift=R('.37') if audit else R(1)/2
        ds=[a*(-1)**i for i,a in enumerate(self.sc)]
        for k in range(count):
            b=(R('.04').log()+(R(200).log())*(k+shift)/count).exp()
            start=R(-64);end=(R(120)/b).log()
            intervals=int(float((end-start)*2))+1
            width=(end-start)/intervals
            moment=[R(0)]*self.D
            for j in range(intervals):
                for node,w in quadrature(48 if audit else 40):
                    x=(start+width*(j+(node+1)/2)).exp()
                    wt=w*x*x*(2*b*(R('1.5')+x*x).sqrt()).bessel_k(0)
                    for i,v in enumerate(modes(acb(0,-x),self.sc)):
                        moment[i]+=wt*v.imag
            self.linear([(ds[i]*moment[j]+ds[j]*moment[i])/2 for i,j in self.pairs])

    def point(self,record,Ldisk=None):
        D=self.D;p=R(record['p']);s=modes(acb(0,-p.sqrt()),self.sc)
        m=record['D']; full=[(i,j) for i in range(m) for j in range(i,m) if i+j+2<=m]
        ix=[m+full.index(pair) for pair in self.pairs]
        eta=2*(R('1.5')/p).sqrt().asinh();beta=(p/(p+R('1.5'))).sqrt()
        for l in range(0,(Ldisk or self.L)+1,2):
            row=record['J'][l//2];U=[R(v) for v in row[:D]]
            real=[v+(w.real if l==0 else 0) for v,w in zip(U,s)]
            imag=[w.imag if l==0 else R(0) for w in s]
            for k,(i,j) in zip(ix,self.pairs):
                real.append(R(row[k])+(U[i]*s[j].real+U[j]*s[i].real)/2)
                imag.append((U[i]*s[j].imag+U[j]*s[i].imag)/2)
            real.append(R(row[-1]));imag.append(1/p.sqrt() if l==0 else R(0))
            norm=max(abs(v.mid()) for v in imag);mult=(beta*(-l*eta).exp()/norm).sqrt()
            self.y.append([(v/norm).mid() for v in imag])
            self.re.append([(v*mult).mid() for v in real]);self.im.append([(v*mult).mid() for v in imag]);self.wscale.append((beta*(-l*eta).exp()*norm).mid())
        self.linear([(self.slopes[i]*s[j].imag+self.slopes[j]*s[i].imag)/2 for i,j in self.pairs])
        c=record['cutoffs'].index(self.L);nt=len(record['ts'])
        for hrow in record['H'][c*nt:(c+1)*nt]:
            h=[R(t) for t in hrow[:D]]
            self.linear([(h[i]*s[j].imag+h[j]*s[i].imag)/2 for i,j in self.pairs])

    def assemble(self,folder,audit=False):
        self.impact(audit)
        paths=sorted(Path(folder).glob('*.json.gz'))
        if len(paths)!=(303 if audit else 300):raise RuntimeError(f'{folder}: only {len(paths)} energies')
        for path in paths:
            with gzip.open(path,'rt') as f:r=json.load(f)
            self.point(r,64 if audit else self.L)
        for k in ['lin','y','re','im']:
            setattr(self,k,arb_mat(getattr(self,k)))
        self.offset=arb_mat([[v] for v in self.offset])

    def residuals(self,x):
        c=arb_mat([[v] for v in x])
        a=self.lin*c+self.offset;y=self.y*c;r=self.re*c;j=self.im*c
        return (np.array([-float(a[k,0]) for k in range(a.nrows())]),
                np.array([float(r[k,0]**2+j[k,0]**2-y[k,0]) for k in range(y.nrows())]))

    def coordinates(self):
        # Numeric SVD selects an invertible change of variables. Apply that
        # change to the original decimal matrices and solution in Arb.
        sample=[]
        for mat in (self.lin,self.y,self.re,self.im):
            ids=np.linspace(0,mat.nrows()-1,min(2*self.n,mat.nrows()),dtype=int)
            for row in ids:
                v=[mat[int(row),j] for j in range(self.n)];norm=max(abs(x).mid() for x in v)
                if norm>0:sample.append([(x/norm).mid() for x in v])
        m=arb_mat(sample);T=None;trace=[]
        for _ in range(4):
            vals=np.asarray(m.tolist(),dtype=float)
            _,sv,vt=np.linalg.svd(vals,full_matrices=False)
            floor=sv[0]*1e-6
            w=vt.T*(np.sqrt(len(sample)/self.n)/np.maximum(sv,floor))
            W=arb_mat(w.tolist())
            m=m*W;T=W if T is None else T*W
            trace.append([float(sv[0]),float(sv[-1])])
            if sv[-1]>floor:break
        return T,trace

    def solve(self,out,side):
        out.mkdir(exist_ok=True)
        T,trace=self.coordinates()
        (out/'conditioning.json').write_text(json.dumps(trace))
        cost=(arb_mat([self.cost])*T).entries()
        # Full energy coverage for spin zero and a deterministic spread over the other rows.
        active_l=set(range(3+self.L//2))|set(range(0,self.lin.nrows(),5))
        active_s=set(range(1,self.y.nrows(),self.L//2+1))|set(range(0,self.y.nrows(),max(3,self.y.nrows()//(2*self.n))))
        active_s.add(0)
        sign=1 if side=='min' else -1
        box=R(100); unboxed=False; n=self.n
        def change(mat,indices):
            return arb_mat([[mat[i,j] for j in range(n)] for i in indices])*T
        lin_cache={}; soc_cache={}
        scratch=Path(f"/tmp/primal_sdpx_{os.getpid()}_{out.name}")
        scratch.mkdir(parents=True,exist_ok=True)
        try:
            for it in range(300):
                lin=sorted(active_l); soc=sorted(active_s)
                new_lin=[i for i in lin if i not in lin_cache]
                if new_lin:
                    la_new=change(self.lin,new_lin)
                    for r_idx,i in enumerate(new_lin):
                        entries=[]
                        for col in range(n):
                            a=la_new[r_idx,col]
                            if a!=0: entries.append((col,dec(-a)))
                        lin_cache[i]=entries
                new_soc=[l for l in soc if l not in soc_cache]
                if new_soc:
                    yy_new=change(self.y,new_soc); rr_new=change(self.re,new_soc)
                    for r_idx,l in enumerate(new_soc):
                        ws=self.wscale[l]; c0=[]; c1=[]; c2=[]
                        for col in range(n):
                            yv=yy_new[r_idx,col]; rv=rr_new[r_idx,col]
                            v0=(ws-1)*yv; v1=(ws+1)*yv; v2=-2*rv
                            if v0!=0: c0.append((col,dec(v0)))
                            if v1!=0: c1.append((col,dec(v1)))
                            if v2!=0: c2.append((col,dec(v2)))
                        soc_cache[l]=(c0,c1,c2)
                nl=len(lin)+(0 if unboxed else 2*n)
                col_rows=[[] for _ in range(n)]; col_vals=[[] for _ in range(n)]
                if not unboxed:
                    for col in range(n):
                        col_rows[col].extend((col,n+col))
                        col_vals[col].extend(('1','-1'))
                base_l=0 if unboxed else 2*n
                for k,i in enumerate(lin):
                    rid=base_l+k
                    for col,s in lin_cache[i]:
                        col_rows[col].append(rid); col_vals[col].append(s)
                for k,l in enumerate(soc):
                    off=nl+3*k; c0,c1,c2=soc_cache[l]
                    for col,s in c0:
                        col_rows[col].append(off); col_vals[col].append(s)
                    for col,s in c1:
                        col_rows[col].append(off+1); col_vals[col].append(s)
                    for col,s in c2:
                        col_rows[col].append(off+2); col_vals[col].append(s)
                ptr=[0]; ids=[]; values=[]
                for col in range(n):
                    ids.extend(col_rows[col]); values.extend(col_vals[col])
                    ptr.append(len(ids))
                del col_rows,col_vals
                b=([] if unboxed else [dec(box)]*(2*n))+[dec(self.offset[k,0]) for k in lin]+['1','1','0']*len(soc)
                inp=dict(P=dict(m=n,n=n,colptr=[0]*(n+1),rowval=[],nzval=[]),
                         A=dict(m=len(b),n=n,colptr=ptr,rowval=ids,nzval=values),
                         b=b,q=[dec(sign*v) for v in cost],
                         cones=[{'NonnegativeConeT':nl}]+[{'SecondOrderConeT':3} for _ in soc])
                src=scratch/'problem.json'; src.write_text(json.dumps(inp,separators=(',',':')))
                del inp,ids,values
                dst=scratch/'point.json'
                if dst.exists(): dst.unlink()
                with (out/f'iter-{it}.log').open('w') as log:
                    ret=subprocess.run([os.environ['FIXEDA_SOLVER'],str(src),'--settings','settings.json','--precision','128','--threads',os.environ.get('PRIMAL_THREADS','16'),'--output',str(dst)],stdout=log,stderr=log)
                if ret.returncode or not dst.exists():raise RuntimeError(f'solver exit {ret.returncode} in {out}')
                pt=json.loads(dst.read_text());c=(T*arb_mat([[R(str(v))] for v in pt['x']])).entries()
                err_l,err_s=self.residuals(c)
                report=dict(D=self.D,L=self.L,side=side,iteration=it,status=pt['status'],
                        value=dec(sum(u*v for u,v in zip(c,self.cost))),max_linear_violation=float(max(err_l)),
                        max_disk_violation=float(max(err_s)),primal_residual=pt['primal_residual'],
                        dual_residual=pt['dual_residual'],objective=pt['objective'],dual_objective=pt['dual_objective'],
                        coefficients=[dec(v) for v in c])
                (out/'latest.json').write_text(json.dumps(report))
                if pt['status'] not in ('Solved','AlmostSolved'):raise RuntimeError(f"{out}: {pt['status']}")
                if max(max(err_s),max(err_l))<1e-9:
                    if not unboxed:
                        report['coordinate_box']=dec(box)
                        (out/'bounded.json').write_text(json.dumps(report))
                        if max(abs(R(str(v))) for v in pt['x']) < box*R('.94'):
                            unboxed=True
                        else:
                            box*=10
                        continue
                    (out/'result.json').write_text(json.dumps(report));return
                for err,active in [(err_l,active_l),(err_s,active_s)]:
                    active.update(int(k) for k in np.argsort(err)[-512:] if err[k]>1e-10)
            raise RuntimeError('exchange did not reach tolerance')
        finally:
            shutil.rmtree(scratch,ignore_errors=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--D',type=int,required=True);ap.add_argument('--side',choices=['min','max'],required=True)
    ap.add_argument('--audit',action='store_true');args=ap.parse_args()
    problem=Problem(args.D,40);out=Path(f'd{args.D}-{args.side}')
    if args.audit:
        data=json.loads((out/'result.json').read_text());problem.assemble('replay',True)
        a,b=problem.residuals([R(x) for x in data['coefficients']])
        (out/'audit.json').write_text(json.dumps(dict(max_linear_violation=float(a.max()),max_disk_violation=float(b.max()),energies=303,max_spin=64)))
    else:
        problem.assemble('train');problem.solve(out,args.side)

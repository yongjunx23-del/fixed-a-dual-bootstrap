"""Best L2 projection of the archived cellwise locality densities onto the global rectangle."""
import json
from pathlib import Path
from flint import arb_mat
from global_spectrum import R,al,au,yl,yu,s0,gauss,dec


def project(d,orders):
    grids=[[R(x) for x in row] for row in d["locality_cells"]]
    domain=[(-au/s0,-al/s0),(-yu/s0**3,-yl/s0**3)]
    area=(domain[0][1]-domain[0][0])*(domain[1][1]-domain[1][0])
    old=d["basis"][1];last=max(orders);cells={};exact=R(0)
    for spec,z in zip(d["locality_modes"],d["local_coefficients"]):
        i,j,p,q=spec
        size=(grids[0][i+1]-grids[0][i])*(grids[1][j+1]-grids[1][j])
        if min(grids[0][i]-domain[0][0],grids[1][j]-domain[1][0]) < -R("1e-65") or min(domain[0][1]-grids[0][i+1],domain[1][1]-grids[1][j+1]) < -R("1e-65"):
            raise ValueError("old support extends outside new rectangle")
        c=R(z);exact+=c*c/size
        mat=cells.setdefault((i,j),arb_mat(old+1,old+1))
        mat[p,q]=c*R((2*p+1)*(2*q+1)).sqrt()
    def overlap(axis,ix):
        la,hi=domain[axis];a,b=grids[axis][ix:ix+2];nodes=gauss((last+old+2)//2)
        low=arb_mat([[w*(1-2*t).legendre_p(i) for i in range(old+1)] for t,w in nodes])
        glob=arb_mat([[(1-2*(a+(b-a)*t-la)/(hi-la)).legendre_p(i) for i in range(last+1)] for t,w in nodes])
        return glob.transpose()*low
    proj=arb_mat(last+1,last+1)
    for (i,j),mat in cells.items():
        proj+=overlap(0,i)*mat*overlap(1,j).transpose()
    stats={}
    for order in orders:
        kept=sum(proj[i,j]**2*(2*i+1)*(2*j+1)/area for i in range(order+1) for j in range(order+1-i))
        stats[order]=dec((1-kept/exact).sqrt())
    return stats


if __name__=="__main__":
    path=Path(__file__).resolve().parent/"results"/"degree_study"/"historical"
    out={k:project(json.loads((path/(k+".json")).read_text()),[3,5,8,10,12,14,16,18,20,32,48]) for k in ["lower","upper"]}
    (path/"locality-projection.json").write_text(json.dumps(out,indent=2))

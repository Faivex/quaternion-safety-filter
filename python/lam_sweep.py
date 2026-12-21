import numpy as np, json
from synthesis import Problem
from design import J,TMAX,DMAX,THMAX,WMAX
pr=Problem(J,TMAX,DMAX,np.sin(THMAX/2),WMAX,gyro=True)
out=[]
for l in np.linspace(-1.6,1.6,41):
    r=pr.solve_alpha(10**l)
    out.append((float(l), None if r is None else float(r['logdetQ'])))
    json.dump(out,open('results/lam_sweep.json','w'))
    print(l, out[-1][1], flush=True)

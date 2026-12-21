import json, glob, os, numpy as np
QBAR=np.sin(np.radians(60)/2); TMAX=1e-4; WMAX=5.0
P=np.array(json.load(open('design_gyro.json'))['P'])
rows=[]
for f in sorted(glob.glob('results/*.json')):
    d=json.load(open(f)); x=np.array(d['x']); u=np.array(d['u']); z=np.array(d['z']); t=np.array(d['t'])
    q=x[:,6:10].copy(); q[q[:,0]<0]*=-1          # true state, hemisphere rep
    zt=np.hstack([q[:,1:], x[:,10:13]])           # TRUE reduced state
    Vt=np.einsum('ij,jk,ik->i',zt,P,zt)           # V from ground truth
    Vz=np.array(d['V'])                           # V as the filter saw it
    dt=np.diff(t)
    rows.append(dict(run=os.path.basename(f).replace('.json',''),
        scn=d['scenario'], cfg=d['config'], seed=d['seed'],
        maxV_true=float(Vt.max()), maxV_log=float(Vz.max()),
        maxqv_true=float(np.linalg.norm(zt[:,:3],axis=1).max()),
        maxw_true=float(np.linalg.norm(zt[:,3:],axis=1).max()),
        maxtau=float(np.abs(u).max()), tau_ok=bool(np.abs(u).max()<=TMAX*(1+1e-9)),
        zmin=float(x[:,2].min()), zmax=float(x[:,2].max()),
        xy_end=[float(x[-1,0]),float(x[-1,1])], xy_max=float(np.abs(x[:,:2]).max()),
        noise_rms=float(np.sqrt(np.mean((z[:,3:]-zt[:,3:])**2))),
        dt_min=float(dt.min()), dt_max=float(dt.max()),
        t_V1=(float(t[np.argmax(Vt>1)]) if (Vt>1).any() else None),
        t_qv=(float(t[np.argmax(np.linalg.norm(zt[:,:3],axis=1)>QBAR)]) if (np.linalg.norm(zt[:,:3],axis=1)>QBAR).any() else None)))
json.dump(rows, open('verify_summary.json','w'), indent=1)
for r in rows: print('%-22s V_true=%9.3f V_log=%9.3f qv=%.3f w=%6.2f tau_ok=%s z=[%.2f,%.2f] xyend=(%.1f,%.1f) noise=%.4f dt=[%.4f,%.4f] tV1=%s tqv=%s'%(
    r['run'],r['maxV_true'],r['maxV_log'],r['maxqv_true'],r['maxw_true'],r['tau_ok'],r['zmin'],r['zmax'],*r['xy_end'],r['noise_rms'],r['dt_min'],r['dt_max'],r['t_V1'],r['t_qv']))

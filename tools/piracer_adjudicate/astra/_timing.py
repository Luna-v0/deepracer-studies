import time, json, numpy as np
import measure as M
f=json.loads(open('out/analysis/fit.json').read())
x=np.array(f['x']); keys=list(M.OBS)
t=time.time(); r=M.residual(x,keys); print('eval s',time.time()-t, len(r))
rho=lambda z: 2*((1+z)**0.5-1)
fs=1.5; cost=0.5*fs**2*np.sum(rho((r/fs)**2)); print('cost',cost, f['cost'])

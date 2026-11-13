import numpy as np, time
from scipy.optimize import minimize

nx = ny = 32; dx = dy = 1000.0; dt = 2.0; nu = 0.25; g = 9.81
wind_spd0, wind_dir0, p_surf0 = 3.4, 120.0, 100820.0
th = np.radians(wind_dir0)
u0 = wind_spd0*np.sin(th); v0 = wind_spd0*np.cos(th); H0 = p_surf0/12000.0
Q_src = np.zeros((ny,nx)); Q_src[12:20,12:20] = 0.008

def fd_step(u,v,h,Q):
    un=u.copy(); vn=v.copy(); hn=h.copy()
    un[1:-1,1:-1]=(u[1:-1,1:-1]-dt*(u[1:-1,1:-1]*(u[1:-1,2:]-u[1:-1,:-2])/(2*dx)+v[1:-1,1:-1]*(u[2:,1:-1]-u[:-2,1:-1])/(2*dy))
        +nu*dt*((u[1:-1,2:]-2*u[1:-1,1:-1]+u[1:-1,:-2])/dx**2+(u[2:,1:-1]-2*u[1:-1,1:-1]+u[:-2,1:-1])/dy**2)
        -dt*g*(h[1:-1,2:]-h[1:-1,:-2])/(2*dx))
    vn[1:-1,1:-1]=(v[1:-1,1:-1]-dt*(u[1:-1,1:-1]*(v[1:-1,2:]-v[1:-1,:-2])/(2*dx)+v[1:-1,1:-1]*(v[2:,1:-1]-v[:-2,1:-1])/(2*dy))
        +nu*dt*((v[1:-1,2:]-2*v[1:-1,1:-1]+v[1:-1,:-2])/dx**2+(v[2:,1:-1]-2*v[1:-1,1:-1]+v[:-2,1:-1])/dy**2)
        -dt*g*(h[2:,1:-1]-h[:-2,1:-1])/(2*dy))
    hn[1:-1,1:-1]=(h[1:-1,1:-1]-dt*((un[1:-1,2:]*h[1:-1,2:]-un[1:-1,:-2]*h[1:-1,:-2])/(2*dx)+(vn[2:,1:-1]*h[2:,1:-1]-vn[:-2,1:-1]*h[:-2,1:-1])/(2*dy))+dt*Q[1:-1,1:-1])
    un[[0,-1],:]=u0; vn[[0,-1],:]=v0; hn[[0,-1],:]=H0
    un[:,[0,-1]]=u0; vn[:,[0,-1]]=v0; hn[:,[0,-1]]=H0
    return un,vn,hn

u=np.ones((ny,nx))*u0; v=np.ones((ny,nx))*v0; h=np.ones((ny,nx))*H0
for _ in range(60): u,v,h = fd_step(u,v,h,Q_src)
np.savez('/workspace/flow_final.npz', u=u, v=v, h=h, u0=u0, v0=v0, H0=H0)

n_var=nx*ny
gy_u,gx_u=np.gradient(u); gy_v,gx_v=np.gradient(v); gy_h,gx_h=np.gradient(h)
Qm=np.zeros((n_var,n_var))
for i in range(nx):
    for j in range(ny):
        idx=i*nx+j
        Qm[idx,idx]=abs(gx_u[i,j]+gy_v[i,j])*1.2+np.hypot(u[i,j],v[i,j])*0.4
        for di,dj in ((-1,0),(1,0),(0,-1),(0,1)):
            ni,nj=i+di,j+dj
            if 0<=ni<nx and 0<=nj<ny:
                Qm[idx,ni*nx+nj]=-0.3*abs(u[i,j]-u[ni,nj])
np.save('/workspace/qubo.npy', Qm)

def E(x,Q=Qm): return float(x@Q@x)
rng=np.random.default_rng(0)
x0=rng.integers(0,2,n_var)
t0=time.time()
res=minimize(E,x0,args=(Qm,),method='BFGS',options={'maxiter':30})
print(f"[BFGS maxiter=30] time={time.time()-t0:.1f}s fun={res.fun:.3e} xrange=[{res.x.min():.2e},{res.x.max():.2e}]",flush=True)

def sa(Q, sweeps=300, seed=0):
    n=Q.shape[0]; r=np.random.default_rng(seed); x=r.integers(0,2,n); p=Q@x; e=float(x@p)
    bx,be=x.copy(),e; T0=float(np.abs(np.diag(Q)).max())
    for s in range(sweeps):
        T=T0*(1e-4/T0)**(s/max(sweeps-1,1))
        for i in r.permutation(n):
            d=1-2*x[i]; dE=d*(Q[i,i]+2*p[i]-2*Q[i,i]*x[i])
            if dE<=0 or r.random()<np.exp(-dE/max(T,1e-12)):
                x[i]=1-x[i]; p+=Q[:,i]*d; e+=dE
                if e<be: be,bx=e,x.copy()
    return bx,be

for sw in (200,600,1500):
    t0=time.time(); bx,be=sa(Qm,sweeps=sw,seed=0)
    print(f"[SA sweeps={sw}] best_E={be:.4f} ones={bx.mean():.2%} t={time.time()-t0:.1f}s",flush=True)

bx,be=sa(Qm,sweeps=1500,seed=1)
print(f"[SA seed=1] best_E={be:.4f} ones={bx.mean():.2%}",flush=True)
randm=np.array([E(rng.integers(0,2,n_var)) for _ in range(5000)])
print(f"[随机] min={randm.min():.2f} p0.1%={np.quantile(randm,0.001):.2f} mean={randm.mean():.2f}",flush=True)
print(f"[平凡解] E(0)={E(np.zeros(n_var,dtype=int)):.2f} E(1)={E(np.ones(n_var,dtype=int)):.2f}",flush=True)

div=gx_u+gy_v; vort=gx_v-gy_u
qf=bx.reshape(nx,ny)
print(f"[corr] qf vs |vort| = {np.corrcoef(qf.ravel(),np.abs(vort).ravel())[0,1]:+.4f}",flush=True)
print(f"[corr] qf vs |div|  = {np.corrcoef(qf.ravel(),np.abs(div).ravel())[0,1]:+.4f}",flush=True)
print(f"[corr] qf vs speed  = {np.corrcoef(qf.ravel(),np.hypot(u,v).ravel())[0,1]:+.4f}",flush=True)
print("DONE",flush=True)

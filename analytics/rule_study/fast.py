"""Test bench only: the seat plan of the algorithm in C (6x faster, same values). Needs gcc (Linux)."""
import ctypes,numpy as np,os
H=os.path.dirname(os.path.abspath(__file__)); SO=os.path.join(H,'..','out','seat_dp.so')
if not os.path.exists(SO): os.makedirs(os.path.dirname(SO),exist_ok=True); os.system(f'gcc -O3 -march=native -ffast-math -shared -fPIC "{H}/seat_dp.c" -o "{SO}"')
L=ctypes.CDLL(SO); P=ctypes.c_void_p
def patch(D):
    def f(theta,rival,rho,start,grid,mono):
        T=100;G=len(grid);k=np.arange(8);fact=np.array([1,1,2,6,24,120,720,5040.]); alone=np.ascontiguousarray(D._dp_values(theta,1000.0,start,floor=float(grid[0]),mono=mono)[0],dtype=float)
        t=np.arange(start,T+1); tau=((t-1)/99.)[:,None]; r=np.array([float(rival[i]) for i in t])[:,None]; lam=D._logit_rate(theta,grid[None],r,tau); lr=rho*D._rival_rate(theta,r,grid[None],tau)
        def pm(l): q=np.exp(-l)[...,None]*l[...,None]**k/fact; q[...,-1]=np.maximum(0,1-q[...,:-1].sum(-1)); return q
        pu=np.zeros((T+2,G,8));pr=np.zeros((T+2,G,8)); pu[t]=pm(lam);pr[t]=pm(lr); ng=np.zeros(T+2,np.int32); ng[t]=np.maximum((grid*lam).argmax(1),(lam>.004).sum(1)).clip(0,G-1)+1
        V=np.zeros((T+2,81,81),np.float32); g=np.ascontiguousarray(grid,dtype=float); L.sd(int(start),G,*[a.ctypes.data_as(P) for a in (g,pu,pr,ng,alone,V)]); return V
    D._seat_dp_values=f

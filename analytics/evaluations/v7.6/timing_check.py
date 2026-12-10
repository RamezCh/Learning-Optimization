import sys,json,time,numpy as np,importlib.util as u
sys.path.insert(0,'analytics'); import testbed as tb
spec=u.spec_from_file_location('m','analytics/experiments/duopoly_v76.py'); m=u.module_from_spec(spec); spec.loader.exec_module(m)
orig=m.p; times=[]
def timed(*a):
    t=time.perf_counter(); r=orig(*a); times.append(time.perf_counter()-t); return r
m.p=timed
tb.set_data('v7'); F=json.load(open(tb.FITS)); k=[x for x in F if x.endswith('AirborneToday_4.csv/4SZttQ')][0]
tb._module=lambda path: m
tb.RIVAL_SEATS=True
_,rev,_=tb._play(('x',k,1,F[k],30,'perfect'))
t=np.array(times); print('calls',len(t),'mean %.4fs p99 %.3fs max %.2fs, calls over 1s: %d'%(t.mean(),np.percentile(t,99),t.max(),(t>1).sum()))

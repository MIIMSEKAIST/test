"""Cross-scan, sustained reach on a current PFM zero contour."""
from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]/'round25/stage'))
from sample import centers,read,CACHE
import numpy as np
import pandas as pd
from scipy import ndimage as nd

def crossing(u,start=-120):
    sign=u<0
    valid=sign[:,0] & ~sign[:,-1] & (np.sum(sign[:,1:]!=sign[:,:-1],axis=1)==1)
    last=(np.argmax(~sign,axis=1)-1).clip(0,u.shape[1]-2)
    a,b=[u[np.arange(len(u)),last+o] for o in [0,1]]
    z=start+5*(last+abs(a)/(abs(a)+abs(b)+1.e-12))
    z[~sign[:,0]]=start
    z[sign.all(1)]=start+5*(u.shape[1]-1)
    return z,valid

def data(name):
    f,nm=read(name)
    def smooth(a):
        return nd.gaussian_filter(a.real,(0,20/nm,20/nm))
    p=smooth(f['p']);t=smooth(f['trace']) if name=='HH' else p
    amp=f['a'];ta=f['ta'] if name=='HH' else amp
    bump=nd.maximum_filter(np.load(CACHE/'ch21hh/height_event_HH.npz')['region'][4:-4,4:-4].astype(bool),33) if name=='HH' else np.zeros(p.shape[1:],bool)
    for key,A,B,mag in ([('tr',t,p,ta),('rt',p,t,amp)] if name=='HH' else [('cc',p,p,amp)]):
        rows=[]
        for k in range(4,len(p)-1):
            if name=='HH' and k==19:continue
            c=centers(A[k-1],nm)
            ok=c.ok & c.x.between(36,len(p[0])-37) & c.y.between(36,len(p[0])-37)
            c=c[ok].copy().reset_index(drop=True)
            pt=c.x.values+1j*c.y.values
            n=c.nx.values+1j*c.ny.values
            line=pt[:,None]+n[:,None]*np.arange(-120,121,5.)[None,:]/nm
            def sample(a,q=line):return nd.map_coordinates(a,[q.imag,q.real],order=1,mode='nearest')
            c['tile']=((c.x*nm//1000)+100*(c.y*nm//1000)).astype(int)
            i,j=np.rint((c.y,c.x)).astype(int)
            c['bump']=bump[i,j]
            c['k']=k
            for offset,label in [(-40,'back'),(0,'at'),(40,'ahead')]:
                loc=pt+n*offset/nm
                c[label]=sample(A[k-1],loc)
                c['amp_'+label]=np.log1p(sample(mag[k-1],loc))
            def zero(a):return crossing(sample(a))
            a0,fa=zero(A[k-1]);a1,fa1=zero(A[k-2]);a2,fa2=zero(A[k-3])
            b0,fb=zero(B[k-1]);b1,fb1=zero(B[k-2]);b2,fb2=zero(B[k-3])
            c['valid']=fa&fb&fa1&fb1&(abs(a0-b0)<=25)&(abs(a1-b1)<=25)&(abs(a0)<=5)
            c['earlier']=fa2&fb2&(abs(a2-b2)<=25)
            c['recent']=a0-a1;c['prior']=a1-a2
            c['recent2']=b0-b1;c['prior2']=b1-b2
            c['agree']=a0-b0
            c['slope']=c.ahead-c.back
            # No right censoring omissions in primary endpoint. Lack of continued connection to -20 counts as 0.
            for tab,z,tag in [(A,a0,'same'),(B,b0,'other')]:
                grid=pt[:,None]+n[:,None]*(z[:,None]+np.arange(-20,101,5.))/nm
                f1=sample(tab[k],grid);f2=sample(tab[k+1],grid)
                width1=crossing(f1,-20)[0].clip(0,100)
                width2=crossing(f2,-20)[0].clip(0,100)
                c[tag]=np.minimum(width1,width2)
                c[tag+'_single']=zero(tab[k])[1]&zero(tab[k+1])[1]
                c[tag+'_one']=width1
            c['dual']=np.minimum(c.other,c.same)
            c['field']=key
            c['V']=f['v'][k-1]
            rows.append(c)
        data=pd.concat(rows,ignore_index=True)
        print(key,len(data),data.valid.sum())
        yield data
if __name__=='__main__':
    q=pd.concat([d for name in ['HH','CC'] for d in data(name)],ignore_index=True)
    q.to_csv(D/'measure.csv.gz',index=False,float_format='%.10g',compression={'method':'gzip','mtime':0})

from pair import D,np,pd

def metrics(z):
    for dt in range(-4,2):
        c='a'+str(dt);z['gap'+str(dt)]=z['e'+c]-z['c'+c]
        if dt!=-4:z['diff'+str(dt)]=z['gap'+str(dt)]-z['gap'+str(dt-1)]
    for p in ['e','c']:
        z[p+'pre']=z[p+'a-1']-z[p+'a-2']
        z[p+'log']=np.log1p(z[p+'a-1'])-np.log1p(z[p+'a-2'])
    z['pre']=z.epre-z.cpre
    z['log']=z.elog-z.clog
    z['accel']=z.pre-z['diff-2']
    return z

def summary():
    tables=[];profiles=[];frames=[];counts=[]
    for src in ['tr','rt','cc']:
        z=metrics(pd.read_csv(D/f'{src}_pairs.csv.gz'))
        for kind in ['full','distance']:
            h=z[z.kind==kind]
            counts.append(pd.read_csv(D/f'{src}_counts.csv').query('kind==@kind'))
            cuts=[('cc',h)] if src=='cc' else [('late',h[h.k>=20]),('early',h[h.k<20])]
            for epoch,p in cuts:
                cases=[('all',p)]
                if kind=='full':
                    cases+=[('outside',p[~p.ebump&~p.cbump]),('dual',p[p.edual&~p.cdual]),
                        ('far',p[p[['ed','ed2','cd','cd2']].min(axis=1)>=40]),
                        ('strong',p[p[['erp','erp2','crp','crp2']].min(axis=1)>=.5]),
                        ('prior',p[abs(p['ea-2']-p['ca-2'])<=1]),
                        ('strict',p[p.eraw_future&p.cstill]),
                        ('tight',p[(abs(p.ewall0-p.cwall0)<=5)&(abs(p.ewall1-p.cwall1)<=10)&(abs(p.ewall2-p.cwall2)<=15)]),
                        ('near',p[p[['ed','ed2','cd','cd2']].max(axis=1)<40])]
                for mode,d in cases:
                    if d.empty:continue
                    key=dict(src=src,epoch=epoch,kind=kind,subset=mode)
                    f=d.groupby('k').pre.agg(['mean','size'])
                    for k,u in f.iterrows():frames.append(dict(**key,k=k,n=int(u['size']),pre=u['mean']))
                    leavek=[d.pre[d.k!=k].mean() for k in f.index]
                    leavet=[d.pre[(d.etile!=k)&(d.ctile!=k)].mean() for k in np.union1d(d.etile,d.ctile)]
                    m=dict(**key,n=len(d),frames=len(f),negative=(f['mean']<0).sum(),byframe=f['mean'].mean(),
                        minK=min(leavek),maxK=max(leavek),minTile=min(leavet),maxTile=max(leavet),sep=d.sep.mean())
                    for c in ['epre','cpre','pre','log','diff-3','diff-2','accel','diff0','diff1']:m[c]=d[c].mean()
                    for c in ['wall0','wall1','wall2','d','d2','ph','rp','rp2','a-2','a-1']:
                        a=d['e'+c]-d['c'+c];m[c]=a.mean();m['abs'+c]=abs(a).mean()
                    tables.append(m)
                    for dt in range(-4,2):profiles.append(dict(**key,dt=dt,event=d['ea'+str(dt)].mean(),
                         control=d['ca'+str(dt)].mean(),gap=d['gap'+str(dt)].mean()))
    t=pd.DataFrame(tables)
    for name,a in [('profiles',profiles),('frames',frames),('summary',tables)]:pd.DataFrame(a).to_csv(D/f'{name}.csv',index=False)
    p=pd.concat(counts,ignore_index=True)
    p['epoch']=np.where(p.src=='cc','cc',np.where(p.k>=20,'late','early'))
    p.groupby(['src','kind','epoch'])[['risk','event','pairs']].sum().to_csv(D/'support.csv')
    print(t.query("epoch!='early' or subset=='all'")[['src','epoch','kind','subset','n','negative','frames','epre','cpre','pre','byframe','maxK','maxTile','diff-2','accel','wall0','wall1','a-2']].round(4).to_string(index=False))
if __name__=='__main__':summary()

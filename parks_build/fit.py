from geo import *
from scipy.optimize import least_squares
import sys
R={}
def dens(P,st=3): 
    l=LineString(list(P)+[P[0]]); return np.array([l.interpolate(t).coords[0] for t in np.arange(0,l.length,st)])
def fit(i):
    sh=shapes(i); o=Osm(i); az=V[str(i)]['location'].get('azimuthAngle'); best=None
    if not sh: return None
    for e in o.all():
        t=e.get('tags',{})
        if t.get('leisure')!='pitch' and t.get('surface') not in('grass','artificial_turf') and t.get('landuse')!='grass' and t.get('building')!='stadium' and t.get('leisure')!='stadium': continue
        try: p=o.poly(e)
        except Exception: continue
        if p is None or p.is_empty: continue
        gs=list(p.geoms) if isinstance(p,MultiPolygon) else [p]; rings=[('o',g.exterior) for g in gs]+[('i',h) for g in gs for h in g.interiors]
        for kind,r in rings:
            q=Polygon(r); 
            if not 6500<q.area<17000 : continue
            B=r
            Bp=np.array([B.interpolate(x,normalized=True).coords[0] for x in np.linspace(0,1,240)])
            for nm,out in (('track',sh[1]),('grass',sh[2])):
                A=dens([(x*FT,y*FT) for x,y in out]); cen=np.array(Polygon(out).centroid.coords[0])*FT; c0=np.array(q.centroid.coords[0])
                from scipy.spatial import cKDTree
                kb=cKDTree(dens(list(B.coords)[:-1],1.0))
                for a0 in ([az-10,az+10] if az is not None else range(0,360,30)):
                    def T(v,X): c,s=math.cos(v[2]),math.sin(v[2]); return np.c_[X[:,0]*c+X[:,1]*s+v[0],-X[:,0]*s+X[:,1]*c+v[1]]
                    th=math.radians(a0); v0=[*(c0-T([0,0,th],cen[None])[0]),th]
                    f=lambda v:kb.query(T(v,A))[0]
                    s=least_squares(f,v0,loss='soft_l1'); rms=float(np.median(f(s.x)))
                    if best is None or rms<best[0]: best=(rms,nm,e['type'],e['id'],kind,*s.x[:2],math.degrees(s.x[2])%360)
    return best
import concurrent.futures as c
if __name__=='__main__':
    ids=[i for i in V if __import__('os').path.exists(f'osm/{i}.json')]
    with c.ProcessPoolExecutor(4) as ex:
        for i,b in zip(ids,ex.map(fit,map(int,ids))):
            print(i,V[i]['name'],'MLB az',V[i]['location'].get('azimuthAngle'),'->',b and [round(x,2) if isinstance(x,float) else x for x in b]); R[i]=b
    json.dump(R,open('fit.json','w'))

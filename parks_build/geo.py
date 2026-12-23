import json,math,numpy as np
from shapely.geometry import Polygon,LineString,MultiPolygon
from shapely.ops import linemerge,polygonize,unary_union
FT=0.3048
O=json.load(open('outline.json'));V=json.load(open('venues.json'));F={eval(k)[0]:sorted(v) for k,v in json.load(open('fence.json')).items()}
def shapes(i):
    o=O.get(str(i)); 
    if not o: return None
    A=lambda P:Polygon(P).buffer(0).area
    big=sorted([x for x in o if len(x['P'])>8 and x['n']<=1 and A(x['P'])>10000],key=lambda x:-A(x['P']))
    home=next(x for x in o if 'home' in x['g']); sec=next(x for x in o if 'second' in x['g'])
    h=np.array(home['P']); s=np.array(sec['P']).mean(0); hx=h[:,0].mean(); hy=h[:,1].max()   # the point of the plate
    k=127.28/math.hypot(s[0]-hx,s[1]-hy)
    loc=lambda P:[((x-hx)*k,(hy-y)*k) for x,y in P]
    return k,loc(big[0]['P']),loc(big[1]['P']),[(loc(x['P'])) for x in o if 'infield_sand' in x['g'] and A(x['P'])>300]
class Osm:
    def __init__(s,i):
        d=json.load(open(f'osm/{i}.json')); s.c=d['c']; la,lo,_=s.c; s.k=(111132.95-559.85*math.cos(2*math.radians(la)),111412.84*math.cos(math.radians(la))-93.5*math.cos(3*math.radians(la)))
        s.n={e['id']:((e['lon']-lo)*s.k[1],(e['lat']-la)*s.k[0]) for e in d['elements'] if e['type']=='node'}
        s.w={e['id']:e for e in d['elements'] if e['type']=='way'}; s.r=[e for e in d['elements'] if e['type']=='relation']
        s.nodes=[e for e in d['elements'] if e['type']=='node' and e.get('tags')]
    def line(s,w): return [s.n[x] for x in w['nodes'] if x in s.n]
    def poly(s,e):
        if e['type']=='way':
            p=s.line(e); return Polygon(p).buffer(0) if len(p)>3 and e['nodes'][0]==e['nodes'][-1] else None
        out={'outer':[], 'inner':[]}
        for m in e['members']:
            if m['type']=='way' and m['ref'] in s.w: 
                l=s.line(s.w[m['ref']]); 
                if len(l)>1: out['inner' if m['role']=='inner' else 'outer'].append(l)
        P=lambda L: unary_union(list(polygonize(linemerge([LineString(l) for l in L]) if len(L)>1 else LineString(L[0])))) if L else Polygon()
        a=P(out['outer']); return a.difference(P(out['inner'])) if not a.is_empty else None
    def all(s): return list(s.w.values())+s.r

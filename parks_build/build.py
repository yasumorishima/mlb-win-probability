from geo import *
from looks import P as LOOK, JA
import csv,os,re,urllib.request,sys
from shapely.geometry import Point,box
from shapely.ops import nearest_points
import fit as FIT
R=json.load(open('fit.json')); H=json.load(open('home.json')); D2R=math.pi/180
GEOM={}
for r in csv.DictReader(open('dl/paths.csv')):
    if r['segment']=='outfield_outer': GEOM.setdefault(r['team'],[]).append((float(r['x']),float(r['y'])))
def dims(y): 
    m=re.search(r'var data = (\[.*?\]);',open(f'dl/dim{y}.html').read(),re.S); return {r['venue_id']:r for r in json.loads(m.group(1))}
DIM={y:dims(y) for y in range(2022,2027)}
def polar(poly,angs,far=True,none=None):
    out=[]
    for a in angs:
        s=LineString([(0,0),(1500*math.sin(a*D2R),1500*math.cos(a*D2R))]); x=s.intersection(poly.boundary)
        r=[math.hypot(*c) for g in (getattr(x,'geoms',[x]) if not x.is_empty else []) for c in g.coords]
        out.append((max if far else min)(r) if r else none)
    return out
ALL=range(-180,181)
def default_outline(f):  # foul ground where no drawing exists: a usual one
    pts=[(f[a+45][1]*math.sin(a*D2R),f[a+45][1]*math.cos(a*D2R)) for a in range(-45,46)]; e0,e1=f[0][1],f[90][1]
    side=lambda e,s:[(s*(e*.7071+0),e*.7071-0),(s*(e*.55+22),e*.55-18),(s*95,45),(s*50,-22),(s*22,-52)]
    return pts+side(e1,1)+side(e0,-1)[::-1]
def five(v,ht):
    a=[v.get('leftLine'),v.get('leftCenter'),v['center'],v.get('rightCenter'),v.get('rightLine')]; a[1]=a[1] or round((a[0]+a[2])/2+8); a[3]=a[3] or round((a[4]+a[2])/2+8); o=[]
    for x in range(-45,46):
        i=min(3,int((x+45)/22.5)); u=(x+45)/22.5-i; s=(1-math.cos(math.pi*u))/2; o.append((x,ht,a[i]+(a[i+1]-a[i])*s))
    return o
HT={2397:13.9,2535:8,5150:13,5340:8,5381:8}
LEVEL=3.4
def height(t):
    for k in('height','building:height'):
        m=re.match(r'[\d.]+',t.get(k,'')); 
        if m: 
            v=float(m.group()); return v*.3048 if "'" in t[k] or 'ft' in t[k] else v
    m=re.match(r'[\d.]+',t.get('building:levels',''))
    if m: return float(m.group())*LEVEL+1.5
    return {'house':7,'residential':8,'detached':7,'garage':4,'shed':3,'apartments':14,'hotel':32,'office':28,'commercial':12,'retail':7,'garages':16,'parking':16,'warehouse':12,'roof':6,'kiosk':3,'church':14}.get(t.get('building'),9)
def ring(g,tol): 
    g=g.simplify(tol); c=list(g.exterior.coords)[:-1] if g.exterior.is_ccw else list(g.exterior.coords)[::-1][:-1]; return [round(v) for p in c for v in p]
def park(i):
    v=V[str(i)]; L=LOOK[i]; fi=v['fieldInfo']; f=[(a,h,d) for a,h,d in F[i]] if i in F else five(fi,HT[i]); sh=shapes(i)
    outl=Polygon(sh[1]).buffer(0) if sh else Polygon(default_outline([(a,d) for a,h,d in f])).buffer(0)
    if sh: grass=polar(Polygon(sh[2]).buffer(0),ALL)
    dd=polar(outl,ALL); foul=lambda a:abs(a)>45
    d=[dd[k] if foul(a) else f[a+45][2] for k,a in enumerate(ALL)]
    if not sh: grass=[max(20,x-15) for x in d]
    b=R.get(str(i)); hm=H.get(str(i)); home=hm[:3] if hm else (b[5:8] if b and b[0]<1.95 else None); approx=bool(hm and hm[3])
    o=Osm(i); res=dict(id=i,n=v['name'],ja=JA[i],turf=1 if 'Artificial' in fi.get('turfType','') else 0)
    if not home:   # no drawing: lay the fence on the mapped pitch
        O[str(i)]=None; import numpy as np
        FIT.shapes=lambda _i:(1,default_outline([(a,x) for a,h,x in f]),default_outline([(a,x-14) for a,h,x in f]),[]); b=FIT.fit(i); FIT.shapes=shapes
        print('   fit',i,b and [round(float(x),2) if not isinstance(x,(str,int)) else x for x in b]); home=b[5:8]; approx=b[0]>2.5
    x0,y0,az=map(float,home); c,s=math.cos(az*D2R),math.sin(az*D2R)
    from shapely.affinity import affine_transform
    M=[c/FT,-s/FT,s/FT,c/FT,(-x0*c+y0*s)/FT,(-x0*s-y0*c)/FT]; T=lambda p:affine_transform(p,M)
    fld=Polygon([(d[k]*math.sin(a*D2R),d[k]*math.cos(a*D2R)) for k,a in enumerate(ALL)][:-1]).buffer(0)
    st=[];city=[]
    near=L.get('near',{})
    for e in o.all():
        t=e.get('tags',{}); 
        if not('building' in t or 'building:part' in t) or t.get('building')=='no' : continue
        try:q=o.poly(e)
        except Exception: continue
        if q is None or q.is_empty: continue
        q=T(q); g=max(getattr(q,'geoms',[q]),key=lambda z:z.area); nm=t.get('name','')
        if any(k in nm for k in near): col,h=near[next(k for k in near if k in nm)]; city.append((g,h,nm,col)); continue
        if (t.get('building') in('stadium','grandstand') or (t.get('leisure')=='stadium')) and q.distance(fld)<120 or (q.distance(fld)<22 and q.area>9000): st.append(q); continue
        if q.distance(fld)<60 and i!=2535: continue
        if 'CN Tower' in nm or i==6130: continue
        if 'building:part' in t and 'building' not in t and q.distance(fld)<300: continue
        city.append((g,height(t)/FT,nm,None))
    foot=unary_union([x.buffer(6) for x in st]+[fld]).buffer(-6) if st else fld
    bowl=[]
    r=polar(foot,ALL,none=0)
    for k in range(361): w=sorted(r[max(0,k-3):k+4]); bowl.append(max(w[len(w)//2],d[k]))
    bowl=[max(sum(bowl[(k+j)%360] for j in range(-6,7))/13,d[k]) for k in range(361)]
    B=[]
    if not (L.get('roof') or {}).get('k') in('dome','air'):
        for g,h,nm,col in city:
            ce=g.centroid; dist=math.hypot(ce.x,ce.y); a=math.degrees(math.atan2(ce.x,ce.y)); ar=g.area
            if ar<500 or (foot.intersection(g).area>.4*ar and not col) or dist>2350: continue
            if abs(a)>105 and h<95: continue
            if h<14: continue
            score=h*math.sqrt(ar)/(dist+200)*(2 if col else 1)*(1.6 if abs(a)<60 else 1)
            B.append((score,g,h,col,nm))
        B.sort(key=lambda z:-z[0]); B=B[:230]
    res['b']=[[round(h),col or 0,*ring(g,4 if h<60 else 2.5)] for _,g,h,col,_ in B]
    res['az']=round(az); 
    if approx: res['approx']=1
    # water: the lines that bound it cut the map; the piece that holds the known point is water
    w=[]
    if L.get('water'):
        a,rr=L['water']; pt=Point(rr*math.sin(a*D2R),rr*math.cos(a*D2R)); ls=[]
        for e in o.r:
            t=e.get('tags',{})
            if t.get('natural') in('water','bay') : ls+=[o.line(o.w[m['ref']]) for m in e['members'] if m['type']=='way' and m['ref'] in o.w]
        for e in o.w.values():
            if e.get('tags',{}).get('natural') in('coastline','water') : ls.append(o.line(e))
        m=o.c[2]*1.0; bb=box(-m,-m,m,m); net=unary_union([LineString(l).intersection(bb.buffer(1)) for l in ls if len(l)>1]+[bb.exterior])
        for g in polygonize(net):
            q=T(g)
            if q.buffer(8).contains(pt): w.append(ring(max(getattr(q,'geoms',[q]),key=lambda z:z.area),8))
        print('   water',i,[len(x)//2 for x in w])
    if w: res['w']=w
    res['mast']=[[round(p.x),round(p.y)] for e in o.nodes if e['tags'].get('man_made')=='mast' for p in [T(Point(o.n[e['id']]))] if math.hypot(p.x,p.y)<700]
    res['d']=[round(x,1) for x in d]; res['h']=[round(h,1) for _,h,_ in f]; gs=[sum(grass[(k+j)%360 if 0<k+j<361 else k] for j in range(-2,3))/5 for k in range(361)]; res['g']=[round(x,1) for x in gs]; res['o']=[round(x) for x in bowl]
    # the shape in earlier seasons, where the fence was moved
    team={2394:('tigers',(2022,)),14:('blue_jays',(2022,)),7:('royals',(2022,2023,2024,2025)),3289:('mets',(2022,))}.get(i)
    old={}
    if team or i==2:
        ys=team[1] if team else (2022,2023,2024); y=ys[-1]; q=DIM[y][i]; anch=[(-45,'lf_line'),(-18,'lf_gap'),(0,'cf'),(18,'rf_gap'),(45,'rf_line')]
        base=[x for _,_,x in f]
        if team:
            pts=[((x-125.42)*2.495,(198.27-yy)*2.495) for x,yy in GEOM[team[0]]]; pg=Polygon(pts).buffer(0); base=polar(pg,range(-45,46))
            assert all(base),i
        else:   # Camden Yards 2022-2024: left field was farther back; the figures on the wall and Savant's give the corners
            K=[(-45,333),(-43,350),(-27,384),(-25,398),(-4,base[41])]
            import bisect
            def line(a):
                if a>=-4: return base[a+45]
                j=max(k for k in range(len(K)) if K[k][0]<=a); (a0,r0),(a1,r1)=K[j],K[j+1]; p,qv=(r0*math.sin(a0*D2R),r0*math.cos(a0*D2R)),(r1*math.sin(a1*D2R),r1*math.cos(a1*D2R)); x=LineString([p,qv]).intersection(LineString([(0,0),(900*math.sin(a*D2R),900*math.cos(a*D2R))])); return math.hypot(x.x,x.y) if not x.is_empty and x.geom_type=='Point' else r0
            base=[line(a) for a in range(-45,46)]
        corr=[(a,q['distance_'+k]-(base[round(a)+45])) for a,k in anch]
        now=DIM[2026][i]; print('   old',i,ys,'gap to Savant',[round(c,1) for _,c in corr],'avg',round(sum(base)/91,1),round(q['avg_fence_distance'],1),'now',round(sum(x for *_,x in f)/91,1),round(now['avg_fence_distance'],1))
        if team:   # the drawing gives the shape, Savant's five distances of that season the exact place
            def fix(a):
                j=max(k for k in range(4) if anch[k][0]<=a); u=(a-anch[j][0])/(anch[j+1][0]-anch[j][0]); return corr[j][1]*(1-u)+corr[j+1][1]*u
            base=[x+fix(a) for a,x in zip(range(-45,46),base)]
            print('      after',round(sum(base)/91,1))
        hh=[q['height_'+k] for _,k in anch] if i!=2 else None
        hts=[round(hh[min(range(5),key=lambda k:abs(anch[k][0]-a))],1) for a in range(-45,46)] if hh else [13.3 if a<-6 else 7 if a<28 else 21 for a in range(-45,46)]
        old={'to':ys[-1],'d':[round(x,1) for x in base],'h':hts}
        if i==14: old['h']=[10]*91
    if old: res['old']=old
    res['look']={k:v for k,v in L.items() if k not in('near','water')}
    # check with the figures of the league
    fg=[(fi.get('leftLine'),-45),(fi.get('center'),0),(fi.get('rightLine'),45)]
    print(i,v['name'],'az',round(az),'~' if approx else '','fence-vs-sign',[round(d[a+180]-x) for x,a in fg if x],'bowl depth',[bowl[a+180]-d[a+180]>0 and round(bowl[a+180]-d[a+180]) for a in(-40,-25,0,25,40,90,180,-90)],'bld',len(res['b']))
    os.makedirs('parks',exist_ok=True); json.dump(res,open(f'parks/{i}.json','w'),separators=(',',':'),ensure_ascii=False)
if __name__=='__main__':
    import warnings; warnings.filterwarnings('ignore')
    for i in map(int,sys.argv[1:]): park(i)

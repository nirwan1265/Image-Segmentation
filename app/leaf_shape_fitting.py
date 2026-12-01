"""Deterministic, growth-bounded registration of stylized leaf templates.

These are geometric priors, not species identification or inferred ground truth.
No GUI, trained model, or extra runtime dependency is required.
"""

from dataclasses import dataclass
from functools import lru_cache
import math

import cv2
import numpy as np


LEAF_SHAPES = ('Orbicular', 'Elliptical', 'Ovate', 'Obovate', 'Cordate', 'Reniform',
               'Lanceolate', 'Oblanceolate', 'Oblong', 'Linear', 'Ensiform', 'Cuneate',
               'Spathulate', 'Deltoid', 'Rhomboid', 'Sagittate', 'Hastate', 'Ellipse')
CROP_SHAPES = ('Maize', 'Wheat', 'Sorghum', 'Rice', 'Barley', 'Arabidopsis', 'Tomato',
               'Soybean', 'Sunflower', 'Tobacco', 'Cassava', 'Cotton', 'Grape',
               'CommonBean', 'Cucumber', 'Potato', 'Pepper', 'Lettuce')


def shape_key(name):
    key = ''.join(c for c in str(name).lower() if c.isalnum())
    return {'elliptical':'ellipse', 'corn':'maize', 'maizecorn':'maize', 'bean':'commonbean',
            'nicotiana':'tobacco', 'tobacconicotiana':'tobacco', 'sword':'ensiform',
            'wedge':'cuneate', 'triangular':'deltoid', 'sagittata':'sagittate',
            'alabardata':'hastate'}.get(key, key)


def _smooth(points, samples=10):
    p = np.asarray(points, float)
    t = np.linspace(0, 1, samples, endpoint=False)[:, None]
    parts = []
    for i in range(len(p)):
        a,b,c,d = p[(i-1)%len(p)], p[i], p[(i+1)%len(p)], p[(i+2)%len(p)]
        parts.append(.5*((2*b)+(-a+c)*t+(2*a-5*b+4*c-d)*t*t+(-a+3*b-3*c+d)*t*t*t))
    return np.concatenate(parts)


@lru_cache(maxsize=40)
def template_mask(name):
    """Shared canonical raster used both by gallery icons and registration."""
    s = shape_key(name)
    canvas = np.zeros((256,256), np.uint8)
    def point(x,y): return (int(round(127.5+112*x)), int(round(127.5+112*y)))
    def poly(points, smooth=False):
        values = _smooth(points) if smooth else np.asarray(points)
        cv2.fillPoly(canvas, [np.array([point(x,y) for x,y in values], np.int32)], 1)
    def oval(cx,cy,rx,ry,angle=0):
        cv2.ellipse(canvas, point(cx,cy), (max(1,round(112*rx)),max(1,round(112*ry))), angle,0,360,1,-1)
    def line(a,b,width=.05): cv2.line(canvas,point(*a),point(*b),1,max(1,round(112*width)))
    def blade(widths, center=None, ymin=-1, ymax=1):
        ys = np.linspace(ymin,ymax,len(widths))
        centers = np.zeros(len(ys)) if center is None else np.asarray(center)
        points = list(zip(centers+widths,ys))+list(zip((centers-widths)[::-1],ys[::-1]))
        poly(points, True)
    if s in ('ellipse','orbicular'): oval(0,0,1,1)
    elif s in ('ovate','obovate'):
        widths = np.array([0,.48,.90,1,.77,.38,.08])
        blade(widths if s=='ovate' else widths[::-1])
    elif s=='cordate':
        poly([(0,-.65),(.45,-.98),(.95,-.68),(.94,-.14),(.60,.45),(0,1),
              (-.60,.45),(-.94,-.14),(-.95,-.68),(-.45,-.98)],True)
    elif s=='reniform':
        poly([(0,-.72),(.60,-.93),(1,-.35),(.83,.55),(.36,.95),(0,.54),
              (-.36,.95),(-.83,.55),(-1,-.35),(-.60,-.93)],True)
    elif s in ('lanceolate','oblanceolate'):
        widths=np.array([0,.23,.67,1,.76,.30,.04])
        blade(widths if s=='lanceolate' else widths[::-1])
    elif s in ('oblong','linear','ensiform'):
        widths={'oblong':[0,.72,1,1,1,.72,0], 'linear':[.03,.22,.23,.23,.23,.20,0],
                'ensiform':[0,.20,.24,.23,.20,.12,0]}[s]
        blade(np.asarray(widths))
    elif s=='cuneate': poly([(-1,-1),(1,-1),(.75,-.40),(0,1),(-.75,-.40)])
    elif s=='spathulate': oval(0,-.38,.88,.62); poly([(-.16,-.20),(.16,-.20),(.12,1),(-.12,1)])
    elif s=='deltoid': poly([(0,-1),(1,.90),(0,.72),(-1,.90)])
    elif s=='rhomboid': poly([(0,-1),(1,0),(0,1),(-1,0)])
    elif s in ('sagittate','hastate'):
        poly([(0,-1),(.57,-.25),(.32,.20),(1,.65 if s=='hastate' else 1),
              (.19,.55),(0,.43),(-.19,.55),(-1,.65 if s=='hastate' else 1),(-.32,.20),(-.57,-.25)])
    elif s in ('maize','sorghum','wheat','rice','barley'):
        profiles={'maize':[0,.24,.44,.50,.43,.28,.07], 'sorghum':[0,.29,.52,.61,.49,.29,.08],
                  'wheat':[0,.14,.19,.18,.15,.09,.02], 'rice':[0,.07,.12,.13,.10,.055,0],
                  'barley':[0,.13,.22,.24,.21,.12,.035]}
        bends={'maize':[.18,.08,-.05,-.12,-.07,.04,.13], 'sorghum':[.06,.02,-.04,-.06,-.02,.02,.03],
               'wheat':[.06,.03,0,-.03,-.02,0,.04], 'rice':[.04,.02,0,-.025,-.02,0,.03],
               'barley':[0,.01,.02,.01,0,-.01,-.02]}
        blade(np.array(profiles[s]),bends[s])
    elif s=='arabidopsis':
        # One leaf blade + petiole, not an entire rosette.
        oval(0,-.28,.69,.66); poly([(-.13,.10),(.13,.10),(.07,1),(-.07,1)])
        poly([(0,-1),(.18,-.85),(-.18,-.85)],True)
    elif s in ('tomato','potato'):
        line((0,-.72),(0,1),.065)
        oval(0,-.71,.28 if s=='tomato' else .34,.27)
        levels=[(-.28,.53,.31,.23),(.20,.47,.27,.20),(.60,.35,.21,.16)]
        if s=='potato': levels=[(-.18,.49,.32,.27),(.42,.37,.26,.23)]
        for y,x,rx,ry in levels:
            for side in (-1,1):
                line((0,y+.17),(side*x,y),.05)
                oval(side*x,y,rx,ry,side*-22)
    elif s=='soybean':
        # Trifoliate compound-leaf prior; use Ovate for one isolated leaflet.
        line((0,.10),(0,1),.06)
        oval(0,-.56,.39,.43)
        for side in (-1,1):
            line((0,.30),(side*.53,.05),.055)
            oval(side*.53,-.02,.37,.43,side*-27)
    elif s in ('sunflower','commonbean'):
        poly([(0,-1),(.56,-.69),(.94,-.21),(.82,.38),(.40,.71),(0,.48),
              (-.40,.71),(-.82,.38),(-.94,-.21),(-.56,-.69)],True)
        line((0,.42),(.02 if s=='sunflower' else -.06,1),.09 if s=='sunflower' else .07)
        if s=='sunflower':
            for side in (-1,1):
                for y,x in [(-.50,.75),(-.18,.96),(.17,.93)]:
                    poly([(side*x,y-.09),(side*(x+.055),y),(side*(x-.05),y+.08)])
    elif s in ('tobacco','pepper'):
        widths=np.array([0,.37,.79,.91,.76,.35,.06]) if s=='tobacco' else np.array([0,.29,.70,.83,.61,.26,.035])
        blade(widths,ymin=-1,ymax=.79)
        line((0,.55),(0,1),.075 if s=='tobacco' else .05)
    elif s=='cassava':
        for angle,length in [(-166,.83),(-128,1),(-90,1.12),(-52,1),(-14,.83)]:
            a=math.radians(angle); end=np.array([math.cos(a),math.sin(a)])*length
            hub=np.array([0,.42]); side=np.array([-math.sin(a),math.cos(a)])*.14
            poly([hub,hub+end*.50+side,hub+end,hub+end*.50-side],True)
        line((0,.38),(0,1),.07)
    elif s in ('cotton','grape','cucumber'):
        points={'cotton':[(0,-1),(.28,-.33),(.96,-.35),(.55,.07),(.81,.57),(.22,.43),(0,.62),
                          (-.22,.43),(-.81,.57),(-.55,.07),(-.96,-.35),(-.28,-.33)],
                'grape':[(0,-1),(.32,-.48),(.94,-.39),(.57,.03),(.93,.50),(.32,.37),(.17,.72),
                         (0,.48),(-.17,.72),(-.32,.37),(-.93,.50),(-.57,.03),(-.94,-.39),(-.32,-.48)],
                'cucumber':[(0,-1),(.43,-.63),(.94,-.32),(.80,.23),(.48,.65),(0,.49),
                            (-.48,.65),(-.80,.23),(-.94,-.32),(-.43,-.63)]}[s]
        poly(points); line((0,.44),(0,1),.08)
    elif s=='lettuce':
        poly([(0,-.92),(.35,-1),(.76,-.72),(.61,-.37),(.98,-.12),(.75,.21),(.94,.49),
              (.52,.73),(.18,.61),(0,1),(-.18,.61),(-.52,.73),(-.94,.49),(-.75,.21),
              (-.98,-.12),(-.61,-.37),(-.76,-.72),(-.35,-1)],True)
    else:
        raise ValueError(f'Unknown leaf shape: {name}')
    canvas.setflags(write=False)
    return canvas


def render_template(name, shape, center, angle, half_width, half_length):
    template=template_mask(name)
    x,y,w,h=cv2.boundingRect(template)
    a=math.radians(angle); minor=np.array([math.sin(a),-math.cos(a)]); major=np.array([math.cos(a),math.sin(a)])
    matrix=np.column_stack((minor*(2*half_width/max(w-1,1)), major*(2*half_length/max(h-1,1))))
    shift=np.asarray(center)-matrix@np.array([x+(w-1)/2,y+(h-1)/2])
    return cv2.warpAffine(template,np.column_stack((matrix,shift)),(shape[1],shape[0]),
                          flags=cv2.INTER_NEAREST,borderValue=0).astype(bool)


def _attached(base, candidate):
    union=base|candidate
    count, labels=cv2.connectedComponents(union.astype(np.uint8),connectivity=8)
    keep=np.zeros(count,bool); keep[np.unique(labels[base])]=True; keep[0]=False
    return keep[labels]


def preserve_and_limit(base, candidate, max_added_fraction=None):
    base=np.asarray(base,bool)
    completed=_attached(base,np.asarray(candidate,bool))
    if max_added_fraction is not None:
        limit=int(math.floor(base.sum()*max_added_fraction))
        added=completed&~base
        if int(added.sum())>limit:
            distance=cv2.distanceTransform((~base).astype(np.uint8),cv2.DIST_L2,5)
            positions=np.flatnonzero(added)
            chosen=np.argsort(distance.ravel()[positions],kind='stable')[:limit]
            limited=base.copy(); limited.ravel()[positions[chosen]]=True
            completed=_attached(base,limited)
    return completed|base


def completed_record(record, base, candidate, fit_info=None):
    """Validate a pending preview, preserve observations, and track inferred pixels."""
    base=np.asarray(base,bool); candidate=np.asarray(candidate,bool)
    current=np.asarray(record['segmentation'],bool)
    if candidate.shape!=base.shape or current.shape!=base.shape or not np.array_equal(current,base):
        raise ValueError('The mask changed after preview. Select it and Preview again before applying.')
    completed=preserve_and_limit(base,candidate)
    meta=dict(record.get('meta') or {})
    previous=meta.get('extended_bool')
    if previous is not None and np.asarray(previous).shape!=base.shape:
        raise ValueError('Existing predicted-pixel metadata is not aligned with this mask.')
    added=completed&~base
    if added.any() or previous is not None:
        meta['extended_bool']=added if previous is None else added|(np.asarray(previous,bool)&base)
        meta['geometry_source']='estimated_or_completed'
        if fit_info: meta['shape_fit']=dict(fit_info)
    return dict(record,segmentation=completed,area=int(completed.sum()),
                bbox=list(cv2.boundingRect(completed.astype(np.uint8))),meta=meta)


@dataclass(frozen=True)
class ShapeFit:
    name: str
    center: tuple
    angle: float
    half_width: float
    half_length: float
    area_penalty: float
    max_added_fraction: float
    coverage: float
    added_fraction: float
    score: float
    evaluations: int

    def complete(self, base, scale=1., offset=(0,0), rotation=0.):
        values=np.array([scale,*offset,rotation],float)
        if not np.isfinite(values).all() or scale<=0: raise ValueError('Invalid manual shape transform.')
        center=(self.center[0]+offset[0],self.center[1]+offset[1])
        candidate=render_template(self.name,base.shape,center,self.angle+rotation,self.half_width*scale,self.half_length*scale)
        manual=scale!=1 or tuple(offset)!=(0,0) or rotation!=0
        return preserve_and_limit(base,candidate,None if manual else self.max_added_fraction)


def fit_shape(mask, name, area_penalty=.6, max_added_fraction=.5, work_size=256):
    """Bounded multistart pattern search; score uncovered tissue + added area.

    A padded, downsampled canvas keeps search bounded on large photographs.
    The final automatic result is capped again at native pixel resolution.
    """
    template_mask(name)  # Unknown species must never silently become an ellipse.
    source=np.asarray(mask)
    if source.ndim!=2: raise ValueError('Leaf fitting requires a 2D mask.')
    if not np.isfinite([area_penalty,max_added_fraction]).all() or area_penalty<.05 or not 0<=max_added_fraction<=2:
        raise ValueError('Use added-area cost >= 0.05 and an added-area limit between 0% and 200%.')
    base=source.astype(bool)
    if int(base.sum())<5: return None
    x,y,w,h=cv2.boundingRect(base.astype(np.uint8))
    crop=base[y:y+h,x:x+w].astype(np.uint8)
    count, components,stats,_=cv2.connectedComponentsWithStats(crop,connectivity=8)
    if count>2:
        largest=1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
        if stats[largest,cv2.CC_STAT_AREA]>=.90*crop.sum(): crop=(components==largest).astype(np.uint8)
    pad=max(8,max(w,h)); factor=min(1.,float(work_size)/(max(w,h)+2*pad))
    ph,pw=max(1,round(h*factor)),max(1,round(w*factor)); margin=max(2,round(pad*factor))
    observed=np.zeros((ph+2*margin,pw+2*margin),np.uint8)
    observed[margin:margin+ph,margin:margin+pw]=cv2.resize(crop,(pw,ph),interpolation=cv2.INTER_NEAREST)
    if observed.sum()<5: return None
    yy,xx=np.nonzero(observed); pts=np.column_stack((xx,yy)).astype(float); centroid=pts.mean(axis=0)
    _,vectors=np.linalg.eigh(np.cov((pts-centroid).T)); major=vectors[:,-1]; minor=np.array([major[1],-major[0]])
    p=pts-centroid; u=p@minor; v=p@major
    center=centroid+minor*(u.min()+u.max())/2+major*(v.min()+v.max())/2
    width=max(2.,np.ptp(u)/2); length=max(2.,np.ptp(v)/2)
    if shape_key(name)=='orbicular': width=length=max(width,length)
    angle=math.degrees(math.atan2(major[1],major[0])); area=int(observed.sum()); reference=observed.astype(bool)
    edge=observed-cv2.erode(observed,np.ones((3,3),np.uint8))
    edge_distance=cv2.distanceTransform(1-edge,cv2.DIST_L2,5)
    evaluations=0; best=None; best_feasible=None
    def evaluate(params):
        nonlocal evaluations,best_feasible
        evaluations+=1
        cx,cy,a,sw,sl=params
        hw,hl=width*math.exp(sw),length*math.exp(sl)
        if shape_key(name)=='orbicular': hw=hl=length*math.exp(sl)
        radians=math.radians(a)
        ex=abs(math.sin(radians))*hw+abs(math.cos(radians))*hl
        ey=abs(math.cos(radians))*hw+abs(math.sin(radians))*hl
        if cx-ex<0 or cy-ey<0 or cx+ex>=observed.shape[1] or cy+ey>=observed.shape[0]:
            return 100.
        candidate=render_template(name,observed.shape,(cx,cy),a,hw,hl)
        intersection=int(np.count_nonzero(candidate&reference)); extra=int(np.count_nonzero(candidate&~reference))/area
        missing=1-intersection/area
        border=candidate&~cv2.erode(candidate.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
        boundary=float(np.minimum(edge_distance[border],3).mean()/3) if border.any() else 1.
        score=3*missing+area_penalty*extra+.06*boundary+.01*(sw*sw+sl*sl)
        if extra<=max_added_fraction and (best_feasible is None or score<best_feasible[0]):
            best_feasible=(score,np.array(params),missing,extra)
        return score+12*max(0.,extra-max_added_fraction)
    seeds=[]
    for turn in (0,30,-30,60,-60,90,180,210,150,240,120,270):
        for stretch in (.85,1.,1.20):
            params=np.array([*center,angle+turn,math.log(stretch),math.log(stretch)])
            seeds.append((evaluate(params),params))
    seeds.sort(key=lambda pair:pair[0])
    # Retain distinct directions, including the opposite apex/base orientation.
    starts=[]
    for score,params in seeds:
        if all(abs(((params[2]-p[2]+180)%360)-180)>=25 for p in starts): starts.append(params)
        if len(starts)==4: break
    span=max(width,length)*2
    lower=np.array([center[0]-.35*span,center[1]-.35*span,-1e9,math.log(.55),math.log(.65)])
    upper=np.array([center[0]+.35*span,center[1]+.35*span,1e9,math.log(1.8),math.log(1.7)])
    for start in starts:
        params=start.copy(); current=evaluate(params)
        for step in (.16,.08,.035,.015):
            increments=np.array([span*step,span*step,100*step,step,step])
            for _ in range(7):
                changed=False
                for dimension in range(5):
                    if shape_key(name)=='orbicular' and dimension in (2,3): continue
                    chosen=params; chosen_score=current
                    for direction in (-1,1):
                        trial=params.copy(); trial[dimension]+=direction*increments[dimension]
                        trial=np.clip(trial,lower,upper)
                        score=evaluate(trial)
                        if score<chosen_score-1e-9: chosen,chosen_score=trial,score
                    if chosen_score<current-1e-9: params,current=chosen,chosen_score; changed=True
                if not changed: break
        if best is None or current<best[0]: best=(current,params)
    if best_feasible is None:
        # No allowed growth is preferable to an unbounded or disconnected guess.
        if max_added_fraction!=0: return None
        best_feasible=(3.,np.array([*center,angle,0.,0.]),1.,0.)
    score,params,missing,extra=best_feasible
    cx,cy,a,sw,sl=params
    hw,hl=width*math.exp(sw),length*math.exp(sl)
    if shape_key(name)=='orbicular': hw=hl=length*math.exp(sl)
    # Account for independently rounded working-image dimensions.
    fx=pw/w; fy=ph/h
    return ShapeFit(name,(x+(cx-margin)/fx,y+(cy-margin)/fy),float(a),hw/factor,hl/factor,
                    float(area_penalty),float(max_added_fraction),1-missing,extra,float(score),evaluations)

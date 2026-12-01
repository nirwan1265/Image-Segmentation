"""Conservative automatic crease proposals and inverse-mapped 2D unfolding.

Geometry scores are heuristics, not biological confidence probabilities.
The source image and stationary tissue are never modified in-place.
"""

from dataclasses import dataclass, asdict
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class Crease:
    pivot: tuple
    direction: tuple
    score: float
    support: float
    gap_px: float
    warnings: tuple = ()
    method: str = 'automatic_shared_outline'

    def info(self): return asdict(self)


def _mask(value):
    mask=np.asarray(value)
    if mask.ndim!=2 or not mask.any(): raise ValueError('Use nonempty 2D masks from the same leaf.')
    return mask.astype(bool)


def manual_crease(a,b):
    points=np.asarray([a,b],float)
    if points.shape!=(2,2) or not np.isfinite(points).all(): raise ValueError('Draw two finite crease points.')
    direction=points[1]-points[0]; length=float(np.linalg.norm(direction))
    if length<3: raise ValueError('Crease points must be at least three pixels apart.')
    return Crease(tuple(points.mean(axis=0)),tuple(direction/length),0.,1.,0.,(), 'manual_two_points')


def reflection_matrix(crease, rotation=0., offset=(0.,0.)):
    pivot=np.asarray(crease.pivot,float); direction=np.asarray(crease.direction,float)
    values=np.array([*pivot,*direction,rotation,*offset],float)
    if not np.isfinite(values).all() or direction.shape!=(2,) or len(offset)!=2:
        raise ValueError('Invalid crease/transform coordinates.')
    angle=math.radians(rotation)
    turn=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
    direction=turn@direction; length=np.linalg.norm(direction)
    if length<1e-9: raise ValueError('Crease needs a nonzero direction.')
    direction/=length; normal=np.array([-direction[1],direction[0]])
    matrix=np.eye(2)-2*np.outer(normal,normal)
    return np.column_stack((matrix,pivot-matrix@pivot+np.asarray(offset,float)))


def warp_flap(mask, rgb, matrix):
    """Inverse raster mapping, not point splatting or edge clamping/closing."""
    mask=_mask(mask); rgb=np.asarray(rgb)
    if rgb.shape!=(*mask.shape,3) or rgb.dtype!=np.uint8: raise ValueError('Image and masks must share an RGB canvas.')
    size=(mask.shape[1],mask.shape[0])
    moved=cv2.warpAffine(mask.astype(np.uint8),matrix,size,flags=cv2.INTER_NEAREST,borderValue=0).astype(bool)
    weights=cv2.warpAffine(mask.astype(np.float32),matrix,size,flags=cv2.INTER_LINEAR,borderValue=0)
    colors=cv2.warpAffine(rgb.astype(np.float32)*mask[...,None],matrix,size,flags=cv2.INTER_LINEAR,borderValue=0)
    colors=np.divide(colors,weights[...,None],out=np.zeros_like(colors),where=weights[...,None]>1e-6)
    colors=np.clip(np.rint(colors),0,255).astype(np.uint8); colors[~moved]=0
    # Measure out-of-frame source centers, without projecting them onto a border.
    yy,xx=np.nonzero(mask); outside=0
    for first in range(0,len(xx),100_000):
        p=np.column_stack((xx[first:first+100_000],yy[first:first+100_000]))@matrix[:,:2].T+matrix[:,2]
        outside+=np.count_nonzero((p[:,0]<-.5)|(p[:,1]<-.5)|(p[:,0]>=mask.shape[1]-.5)|(p[:,1]>=mask.shape[0]-.5))
    return moved,colors,outside/len(xx)


def unfold(static, flap, rgb, crease, rotation=0., offset=(0.,0.)):
    static,flap=_mask(static),_mask(flap)
    if static.shape!=flap.shape: raise ValueError('Both parts must share the original image coordinates.')
    matrix=reflection_matrix(crease,rotation,offset)
    moved,colors,clipped=warp_flap(flap,rgb,matrix)
    overlap=np.count_nonzero(moved&static)/max(1,int(moved.sum()))
    result=static|moved
    image=np.zeros_like(rgb); image[moved]=colors[moved]; image[static]=np.asarray(rgb)[static]
    warnings=list(crease.warnings)
    if np.count_nonzero(flap&~static)/int(flap.sum())>.05:
        warnings.append('The main mask does not cover the old flap footprint; hidden tissue there is not reconstructed.')
    if overlap>.15: warnings.append(f'Reflected flap overlaps stationary tissue by {overlap:.0%}; check the crease.')
    if clipped>.01: warnings.append(f'{clipped:.1%} of the flap would leave the image; adjust the crease/position.')
    if not moved.any(): warnings.append('The reflected flap is outside the image.')
    return dict(mask=result,image=image,mirrored_mask=moved,transformed_only=moved&~static,
                matrix=matrix,overlap_fraction=float(overlap),clipped_fraction=float(clipped),
                warnings=list(dict.fromkeys(warnings)))


def _edge(mask):
    return mask&~cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8),
                         borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)


def estimate_crease(static,flap,work_size=512):
    """Fit robust lines to nearby *boundaries*, including nested flap masks.

    A whole visible leaf mask plus its flap subset often exposes the outer
    crease. Disjoint visible parts may expose only an occlusion edge instead.
    No flap-axis fallback is silently substituted for a missing crease.
    """
    static,flap=_mask(static),_mask(flap)
    if static.shape!=flap.shape: raise ValueError('Masks must use the same image canvas.')
    x,y,w,h=cv2.boundingRect((static|flap).astype(np.uint8)); scale=min(1.,work_size/max(w,h))
    size=(max(1,round(w*scale)),max(1,round(h*scale)))
    a=cv2.resize(static[y:y+h,x:x+w].astype(np.uint8),size,interpolation=cv2.INTER_NEAREST).astype(bool)
    b=cv2.resize(flap[y:y+h,x:x+w].astype(np.uint8),size,interpolation=cv2.INTER_NEAREST).astype(bool)
    if not a.any() or not b.any(): raise ValueError('A part is too small to estimate a crease.')
    ea,eb=_edge(a),_edge(b)
    distance,labels=cv2.distanceTransformWithLabels((~ea).astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    sy,sx=np.nonzero(ea); sites=np.zeros((int(labels.max())+1,2),float)
    sites[labels[sy,sx]]=np.column_stack((sx,sy))
    by,bx=np.nonzero(eb); gap=distance[by,bx]; nearest=float(gap.min())
    diagonal=math.hypot(*a.shape); gap_limit=max(3.,.04*diagonal)
    if nearest>gap_limit: raise ValueError('Parts are too far apart for an automatic crease. Draw the crease explicitly.')
    band=max(1.5,.008*diagonal)
    keep=gap<=min(gap_limit,nearest+band)
    first=np.column_stack((bx[keep],by[keep])); second=sites[labels[by[keep],bx[keep]]]
    points=(first+second)/2
    if len(points)<6: raise ValueError('Not enough shared outline to estimate a crease. Draw two crease points.')
    if len(points)>800: points=points[np.linspace(0,len(points)-1,800).astype(int)]
    fy,fx=np.nonzero(b); ay,ax=np.nonzero(a)
    flap_points=np.column_stack((fx,fy)); static_points=np.column_stack((ax,ay))
    sample=flap_points[::max(1,len(flap_points)//5000)]
    tolerance=max(1.,.007*diagonal)
    rng=np.random.default_rng(1729)
    seeds=[]
    mean=points.mean(axis=0); _,_,v=np.linalg.svd(points-mean,full_matrices=False)
    seeds.append((mean,v[0]))
    for i,j in rng.integers(0,len(points),size=(100,2)):
        d=points[j]-points[i]; length=np.linalg.norm(d)
        if length>=max(4.,.08*diagonal): seeds.append(((points[i]+points[j])/2,d/length))
    proposals=[]
    for pivot,direction in seeds:
        for _ in range(2):
            normal=np.array([-direction[1],direction[0]])
            inliers=np.abs((points-pivot)@normal)<=tolerance
            if inliers.sum()<6: break
            subset=points[inliers]; pivot=subset.mean(axis=0)
            _,_,v=np.linalg.svd(subset-pivot,full_matrices=False); direction=v[0]
        if inliers.sum()<6: continue
        normal=np.array([-direction[1],direction[0]])
        support=float(inliers.mean()); span=float(np.ptp((points[inliers]-pivot)@direction))
        if span<max(5.,.10*math.sqrt(b.sum())): continue
        if any(abs(np.dot(direction,p['direction']))>.985 and abs((pivot-p['pivot'])@normal)<2*tolerance for p in proposals): continue
        signed_b=(flap_points-pivot)@normal
        signed_a=(static_points-pivot)@normal
        if nearest<.5 and np.sign(signed_b.mean())==np.sign(signed_a.mean()):
            pivot=pivot-.5*np.sign(signed_b.mean())*normal
        crease=Crease(tuple(pivot),tuple(direction),0.,support,nearest)
        matrix=reflection_matrix(crease)
        mapped=np.rint(sample@matrix[:,:2].T+matrix[:,2]).astype(int)
        inside=(mapped[:,0]>=0)&(mapped[:,0]<size[0])&(mapped[:,1]>=0)&(mapped[:,1]<size[1])
        overlap=np.count_nonzero(a[mapped[inside,1],mapped[inside,0]])/len(sample)
        side_b=max(float((signed_b>=-1).mean()),float((signed_b<=1).mean()))
        side_a=max(float((signed_a>=-1).mean()),float((signed_a<=1).mean()))
        score=1.5*support+.4*side_b+.2*side_a+.2*min(1.,span/math.sqrt(b.sum()))-2*overlap-nearest/gap_limit*.2
        proposals.append(dict(pivot=pivot,direction=direction,score=score,support=support,overlap=overlap,
                              side=side_b,main_side=side_a,span=span))
    if not proposals: raise ValueError('No stable straight crease found. Draw two crease points.')
    proposals.sort(key=lambda p:p['score'],reverse=True); best=proposals[0]; warnings=[]
    if best['support']<.55 or best['side']<.9: warnings.append('Shared outline does not support one clear straight crease.')
    if best['main_side']<.75: warnings.append('The proposed crease cuts across much of the stationary leaf.')
    if best['overlap']>.15: warnings.append('The shared boundary may be an occlusion edge, not the actual fold crease.')
    if len(proposals)>1 and best['score']-proposals[1]['score']<.12:
        warnings.append('Several crease lines fit similarly; inspect or draw the crease.')
    if nearest>max(2.,.02*diagonal): warnings.append('There is a noticeable gap between the selected parts.')
    # Coordinate convention uses one uniform scale with nearest-pixel sampling.
    pivot=(x+float(best['pivot'][0])/scale,y+float(best['pivot'][1])/scale)
    return Crease(pivot,tuple(map(float,best['direction'])),float(best['score']),best['support'],nearest/scale,tuple(warnings))


def suggest_flap(masks):
    if len(masks)<2: raise ValueError('Select the main leaf and its folded flap as separate masks.')
    values=[_mask(mask) for mask in masks]
    if any(mask.shape!=values[0].shape for mask in values): raise ValueError('Selected masks are not aligned.')
    proposals=[]; errors=[]
    for index,flap in enumerate(values):
        static=np.logical_or.reduce([mask for i,mask in enumerate(values) if i!=index])
        try:
            crease=estimate_crease(static,flap)
            prior=.15 if flap.sum()<static.sum() else -.15
            proposals.append((crease.score+prior,index,crease))
        except ValueError as exc: errors.append(str(exc))
    if not proposals: return int(np.argmin([m.sum() for m in values])),None,errors[0] if errors else 'Draw the crease.'
    proposals.sort(key=lambda row:row[0],reverse=True); _,index,crease=proposals[0]
    warning=''
    if len(proposals)>1 and proposals[0][0]-proposals[1][0]<.12:
        warning='Folded-part choice is ambiguous; confirm which mask is the flap.'
    return index,crease,warning

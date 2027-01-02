"""Find inspectable camera targets in 3D localisations. No dataset or GUI dependency.

The result describes appearance in sampled data. A branch candidate is not an
anatomical label or evidence of flow connectivity. All lengths use the input unit.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from collections import Counter, deque
import math

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

VERSION = "1.2"
GRIDS = (120, 180)
NEIGHBOURS = np.ones((3, 3, 3), bool)


@dataclass
class Target:
    kind: str
    center: np.ndarray
    axes: np.ndarray
    height: float
    slab: float
    junction: np.ndarray
    paths: np.ndarray
    score: float
    evidence: dict

    def record(self):
        result = asdict(self)
        for key in ("center", "axes", "junction", "paths"):
            result[key] = result[key].tolist()
        return result


def unit(x):
    return x / max(float(np.linalg.norm(x)), 1.e-14)


def skeletons(points, lo, hi, grid):
    """Smooth point counts at a relative scale. Retain two density levels."""
    cell = float(np.max(hi-lo))/grid
    origin = lo - 4*cell
    shape = np.ceil((hi-lo)/cell).astype(int)+9
    ijk = np.floor((points-origin)/cell).astype(np.int32)
    ok = ((ijk>=0) & (ijk<shape)).all(axis=1)
    counts = np.bincount(np.ravel_multi_index(ijk[ok].T,shape),minlength=int(np.prod(shape)))
    density = ndi.gaussian_filter(counts.reshape(shape).astype('f'),1.05,mode="constant")
    occupied = density[counts.reshape(shape)>0]
    if not len(occupied): return
    peak = float(np.percentile(occupied,98))
    # The floor excludes the halo of an isolated sample.
    for fraction in (.12,.32):
        cutoff = max(.075, peak*fraction)
        mask = density>=cutoff
        sk = skeletonize(mask,method="lee")
        coords = np.argwhere(sk)
        if len(coords)<16:continue
        degree = ndi.convolve(sk.astype(np.uint8),NEIGHBOURS.astype(np.uint8),mode="constant")[tuple(coords.T)]-1
        yield origin+(coords+.5)*cell,degree,density[tuple(coords.T)],cell,fraction


def seeds(xyz, degree, strength, cell):
    """Non-maximum suppression keeps one busy area from filling every slot."""
    tree = cKDTree(xyz)
    for kind,ok,limit,spacing in (("branch",degree>=3,90,3.5),("segment",degree==2,55,8.)):
        used = np.zeros(len(xyz),bool)
        candidates = np.flatnonzero(ok)
        count = 0
        for i in candidates[np.argsort(-strength[candidates],kind="stable")]:
            if used[i]:continue
            used[tree.query_ball_point(xyz[i],spacing*cell)] = True
            yield kind,int(i)
            count += 1
            if count>=limit:break


def arms_at(xyz, graph, seed, radius, kind):
    """Follow connected 3D skeleton paths out of a small junction neighbourhood."""
    origin = xyz[seed]
    d = {seed:0.}
    parent = {seed:None}
    queue = deque([seed])
    while queue:
        i = queue.popleft()
        for j in graph[i]:
            if j in d:continue
            d[j] = float(np.linalg.norm(xyz[j]-origin))/radius
            if d[j] <= 1.10:
                parent[j] = i
                queue.append(j)

    # Count long connected arms again farther out. Four-way crossings, a single
    # bent tube and short spurs must not pass the three-arm test.
    def groups(cut):
        outer = {i for i in parent if d[i]>=cut}
        result = []
        while outer:
            todo = [outer.pop()]
            part = []
            while todo:
                j = todo.pop()
                part.append(j)
                for k in graph[j]:
                    if k in outer:
                        outer.remove(k)
                        todo.append(k)
            if min(d[i] for i in part)<cut+.17 and max(d[i] for i in part)>.88:
                result.append(part)
        return result

    want = 3 if kind=="branch" else 2
    parts = groups(.28)
    if len(parts)!=want or len(groups(.51))!=want:return
    paths = []
    for part in parts:
        j = min(part,key=lambda i:(abs(d[i]-1.),i))
        chain = []
        while j is not None:
            chain.append(xyz[j])
            j = parent[j]
        chain = np.asarray(chain[::-1])
        arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(chain,axis=0),axis=1))]
        if arc[-1]>1.55*radius:return
        length = np.linspace(0.,arc[-1],17)
        path = np.stack([np.interp(length,arc,a) for a in chain.T],axis=1)
        paths.append(path)
    paths = np.asarray(paths)
    directions = np.stack([unit(path[-1]-origin) for path in paths])
    dots = (directions@directions.T)[np.triu_indices(want,1)]
    if dots.max()>math.cos(math.radians(36 if want==3 else 123)):return
    if want==3 and np.linalg.norm(directions.sum(axis=0))>1.60:return
    return paths


def orientations(paths, overview):
    """Look across the local branch plane or perpendicular to the shaft."""
    center = paths[0,0]
    vectors = paths[:,-1]-center
    axis = unit(vectors[0]-vectors[np.argmin(vectors@vectors[0])])
    up,eye = overview[1],overview[2]
    if len(paths)==3:
        _,_,vh = np.linalg.svd((paths-center).reshape(-1,3),full_matrices=False)
        normal = vh[-1]
        angles = (0.,-15.,15.)
    else:
        normal = eye-axis*(axis@eye)
        if np.linalg.norm(normal)<.05:normal = up-axis*(axis@up)
        normal = unit(normal)
        angles = (0.,30.,60.,90.,120.,150.)
    for angle in angles:
        t = math.radians(angle)
        n = unit(normal*math.cos(t)+np.cross(axis,normal)*math.sin(t)+axis*(axis@normal)*(1-math.cos(t)))
        if n@eye<0:n = -n
        right = unit(axis-n*(axis@n))
        if right@overview[0]<0:right = -right
        vertical = np.cross(n,right)
        # Slight roll keeps a shaft legible while giving a fork room on both sides.
        for roll in ((-18.,18.) if len(paths)==3 else (18.,)):
            r = math.radians(roll)
            x = math.cos(r)*right+math.sin(r)*vertical
            yield np.stack([x,np.cross(n,x),n])


def support(local, frames, paths, radius, nframes):
    """Require measured support along every arm, including the final instant."""
    m = len(paths)
    distances,idx = cKDTree(paths.reshape(-1,3)).query(local,distance_upper_bound=.175*radius)
    close = np.isfinite(distances)
    if close.sum()<12*m:return
    width = max(.065,min(.175,float(np.quantile(distances[close],.72))/radius*1.42))*radius
    inside = distances<=width
    arm = idx//17
    step = idx%17
    good = inside & (step>=3)
    bins = np.minimum(5,(step[good]-3)*6//14)
    counts = np.bincount(arm[good]*6+bins,minlength=m*6).reshape(m,6)
    if counts.min()<1 or counts.sum(axis=1).min()<12:return
    if np.count_nonzero(np.linalg.norm(local-paths[0,0],axis=1)<.19*radius)<4:return
    hits = np.bincount(frames[good]*m+arm[good],minlength=nframes*m).reshape(nframes,m)
    # A dense island beyond a gap must not masquerade as a continuous arm.
    if np.min(counts.min(axis=1)/counts.mean(axis=1))<.16:return
    zones = np.minimum(2,(step[good]-3)*3//14)
    support_by_zone = np.bincount((frames[good]*m+arm[good])*3+zones,
                                  minlength=nframes*m*3).reshape(nframes,m,3)
    present = (support_by_zone>0).all(axis=(1,2))
    if not present[-1] or present.mean()<.80:return
    # Compare the supported core against a surrounding annulus of about three
    # times its cross-sectional area. Reject diffuse clouds with accidental ridges.
    outer = cKDTree(paths.reshape(-1,3)).query(local,distance_upper_bound=2*width)[0]
    ring = (outer>width)&(outer<=2*width)
    contrast = (3*inside.sum()+1)/(ring.sum()+1)
    if contrast<2.0:return
    balance = float(counts.sum(axis=1).min()/counts.sum(axis=1).max())
    continuity = float(np.quantile(counts,.15)/max(1.,counts.mean()))
    return width,inside,dict(samples=nframes,visible_samples=int(present.sum()),
        end_counts=hits[-1].tolist(),arm_bins=counts.tolist(),contrast=float(contrast),
        balance=balance,continuity=continuity)


def fork_silhouette(q, rays):
    """Check two projected rings for three distinct, well separated lobes.

    A thick oblique tube can split in a noisy skeleton. A fourth strong lobe
    can mean a crossing. Reject either if the rendered outline is ambiguous.
    """
    from scipy.signal import find_peaks
    radial = np.linalg.norm(q,axis=1)
    quality = []
    expected = np.arctan2(rays[:,1],rays[:,0])
    for low,high in ((.38,.65),(.68,.98)):
        ring=q[(radial>=low)&(radial<=high)]
        if len(ring)<18:return 0.
        theta=np.arctan2(ring[:,1],ring[:,0])
        bins=np.bincount((np.floor((theta+np.pi)*72/(2*np.pi)).astype(int)%72),minlength=72)
        signal=ndi.gaussian_filter1d(bins.astype(float),1.4,mode="wrap")
        signal/=max(signal.max(),1.e-12)
        peaks,info=find_peaks(np.tile(signal,3),height=.13,prominence=.12,distance=6)
        keep=(peaks>=72)&(peaks<144)
        angles=((peaks[keep]-72)+.5)*(2*np.pi/72)-np.pi
        if len(angles)!=3:return 0.
        diff=np.abs(np.angle(np.exp(1j*(expected[:,None]-angles))))
        if len(set(diff.argmin(axis=1)))!=3 or diff.min(axis=1).max()>math.radians(30):return 0.
        gaps=np.diff(np.r_[angles,angles[0]+2*np.pi])
        if gaps.min()<math.radians(32) or gaps.max()>math.radians(198):return 0.
        quality.append(float(info["prominences"][keep].min())*min(1.,gaps.min()/1.35))
    return math.sqrt(quality[0]*quality[1])


def evaluate(points, frames, nframes, tree, paths, radius, aspect, overview, cell, level, perspective):
    center = paths[0,0]
    ids = np.asarray(tree.query_ball_point(center,2.6*radius),int)
    if len(ids)<36:return
    local = points[ids]
    measured = support(local,frames[ids],paths,radius,nframes)
    if measured is None:return
    width,inside,stats = measured
    evidence = stats["visible_samples"]/nframes
    strength = math.log1p(min(stats["end_counts"]))*math.sqrt(evidence)
    strength *= (.35+stats["balance"])**.35*(.12+stats["continuity"])**1.1
    strength *= min(10.,stats["contrast"])**.28
    best = None
    flat = paths.reshape(-1,3)
    for axes in orientations(paths,overview):
        xy = (paths[:,-1]-center)@axes[:2].T
        norms = np.linalg.norm(xy,axis=1)
        if norms.min()<.63*radius:continue
        rays = xy/norms[:,None]
        cosine = (rays@rays.T)[np.triu_indices(len(paths),1)].max()
        if cosine>math.cos(math.radians(55)):continue
        uvw = (flat-center)@axes.T
        # Keep the junction on the optical axis. Only move the slice in depth.
        mid = .70*(uvw.min(axis=0)+uvw.max(axis=0))/2
        if len(paths)==3:mid[:2]=0.
        mid[2] = .5*(uvw[:,2].min()+uvw[:,2].max())
        aim = center+mid@axes
        half = np.max(np.abs(uvw-mid),axis=0)+1.35*width
        slab = float(half[2])
        if slab>.55*radius:continue
        height = 2.*max(half[0]/aspect,half[1],.56*radius)
        if perspective:
            # Cover near-side magnification at a 50 degree vertical field angle.
            height += 2.*math.tan(math.radians(25.))*slab
        q = (local-aim)@axes.T
        mag = 1.-q[:,2]*(2*math.tan(math.radians(25.))/height) if perspective else 1.
        visible = ((np.abs(q[:,2])<=slab)&(np.abs(q[:,0])<=.5*height*aspect*mag)&
                   (np.abs(q[:,1])<=.5*height*mag))
        purity = float((inside&visible).sum()/max(1,visible.sum()))
        if purity<.50:continue
        retained = float((inside&visible).sum()/inside.sum())
        if retained<.82:continue
        # Reject junctions with all tips on the same side of the target.
        if len(paths)==3 and np.linalg.norm(rays.sum(axis=0))>1.05:continue
        coverage = min(1.,2.*radius/(height*aspect))
        separation = math.sqrt(max(0.,1.-cosine))
        silhouette = 1.
        if len(paths)==3:
            projected=q[visible,:2]
            if perspective:projected=projected/mag[visible,None]
            silhouette=fork_silhouette(projected/radius,rays)
            if silhouette<.35:continue
        score = silhouette**.72*strength*purity**1.5*retained*coverage**.4*separation**.4
        score *= (.83+.17*abs(float(axes[2]@overview[2])))*(.88+.12*min(radius/cell/17,1.))
        if best is None or score>best.score:
            extra = dict(stats,silhouette=silhouette,near_path_fraction=purity,retained_fraction=retained,
                min_projected_angle_deg=math.degrees(math.acos(float(np.clip(cosine,-1.,1.)))),
                sampling_cell=float(cell),density_fraction=float(level),radius=float(radius),support_radius=float(width))
            best=Target("branch" if len(paths)==3 else "segment",aim,axes,float(height),slab,
                        center,paths,float(score),extra)
    return best

def repeated_fork(target,candidates):
    """Require agreement under a change of grid spacing or density threshold.

    A different camera on the same skeleton is not independent evidence.
    Direction matching is one-to-one and insensitive to how the arms were ordered.
    """
    from itertools import permutations
    def directions(t):
        return np.stack([unit(q[-1]-t.junction) for q in t.paths])
    a=directions(target)
    config=lambda t:(t.evidence["sampling_cell"],t.evidence["density_fraction"])
    seen={config(target)}
    for other in candidates:
        if other.kind!="branch" or config(other) in seen:continue
        radius=min(target.evidence["radius"],other.evidence["radius"])
        if np.linalg.norm(other.junction-target.junction)>.35*radius:continue
        dots=a@directions(other).T
        if any(min(dots[j,k] for j,k in enumerate(order))>=math.cos(math.radians(35))
               for order in permutations(range(3))):
            seen.add(config(other))
    target.evidence["supporting_configurations"]=[list(v) for v in sorted(seen)]
    return len(seen)>=2


def bounded_sample(sample):
    """Give each instant the same point budget without keeping full frames in memory."""
    xyz = np.asarray(sample).reshape(-1,3)
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    if len(xyz)>32000:
        xyz = xyz[np.linspace(0,len(xyz)-1,32000,dtype=int)]
    return np.asarray(xyz,float)


def find_targets(samples, overview=None, aspect=16/9, perspective=False, limit=4):
    """Rank spatially distinct branches and segments from chronological N by 3 arrays.

    The last array must represent the final displayed instant. Empty arrays count
    against visibility. Inputs must already share one physical coordinate system.
    Return an empty list if the observations do not justify a close-up.
    """
    overview = np.eye(3) if overview is None else np.asarray(overview,float)
    if overview.shape!=(3,3) or not np.all(np.isfinite(overview)):
        raise ValueError("Expected a finite 3 by 3 camera basis.")
    if not isinstance(limit,int) or limit<1:raise ValueError("Expected a positive limit.")
    if not np.isfinite(aspect) or aspect<=0:raise ValueError("Expected a positive aspect ratio.")
    parts = [bounded_sample(sample) for sample in samples]
    meta = dict(version=VERSION,samples=len(parts),points_per_sample=[len(a) for a in parts],
                grids=list(GRIDS),aspect=float(aspect),perspective=bool(perspective))
    if not parts or len(parts[-1])<4 or sum(map(len,parts))<32:return [],meta
    xyz = np.concatenate(parts)
    frame = np.repeat(np.arange(len(parts)),[len(a) for a in parts])
    lo,hi = np.quantile(xyz,[.001,.999],axis=0)
    if not np.isfinite(hi-lo).all() or np.max(hi-lo)<=0:return [],meta
    # Remove numerical outliers before constructing any voxel indices.
    margin = .02*np.max(hi-lo)
    keep = ((xyz>=lo-margin)&(xyz<=hi+margin)).all(axis=1)
    xyz,frame = xyz[keep],frame[keep]
    tree = cKDTree(xyz)
    candidates = []
    counts = Counter()
    for grid in GRIDS:
        for nodes,degree,density,cell,level in skeletons(xyz,lo,hi,grid):
            node_tree = cKDTree(nodes)
            graph = node_tree.query_ball_tree(node_tree,1.75*cell)
            for kind,seed in seeds(nodes,degree,density,cell):
                for length in (11.,18.):
                    radius = length*cell
                    counts["tested"]+=1
                    paths = arms_at(nodes,graph,seed,radius,kind)
                    if paths is None:continue
                    counts[kind+"_geometry"]+=1
                    target=evaluate(xyz,frame,len(parts),tree,paths,radius,aspect,overview,cell,level,perspective)
                    if target is not None:
                        candidates.append(target)
                        counts[kind+"_supported"]+=1
    picked = []
    for kind in ("branch","segment"):
        group = []
        for entry in sorted((v for v in candidates if v.kind==kind),key=lambda v:-v.score):
            if kind=="branch" and not repeated_fork(entry,candidates):continue
            if all(np.linalg.norm(entry.junction-v.junction)>.85*max(entry.evidence["radius"],v.evidence["radius"])
                   for v in group):
                group.append(entry)
                if len(group)==limit:break
        picked.extend(group)
    meta["counts"]=dict(counts)
    return picked,meta

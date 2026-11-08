# 中文说明：管状几何算法：EDT 估计支撑半径；共享节点、中心线平滑、半径平滑与等弧长采样。
"""A connected, regularized tubular *display* model, not measured lumen radii."""
from __future__ import annotations
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def centerline_paths(coords, radii, *, spacing, min_leaf_mm=.06):
    """Collapse junction voxel clusters, trace chains, and smooth between shared nodes.

    Coordinates and returned sample positions are in voxel-index units. Radius
    values are in mm. Shared junction endpoints remain exactly shared.
    """
    coords=np.asarray(coords,dtype=float)
    radii=np.asarray(radii,dtype=float)
    # 以 26 邻域构图；分叉体素簇合并成各分支共享的节点。
    pairs=cKDTree(coords).query_pairs(np.sqrt(3)+.01,output_type='ndarray')
    adjacency=[[] for _ in coords]
    for a,b in pairs:
        adjacency[a].append(int(b)); adjacency[b].append(int(a))
    degrees=np.asarray([len(a) for a in adjacency])
    junction=degrees>=3
    ids=np.flatnonzero(junction)
    mapping=np.full(len(coords),-1,dtype=int); mapping[ids]=np.arange(len(ids))
    selected=pairs[junction[pairs].all(axis=1)]
    if len(ids):
        selected=mapping[selected]
        graph=coo_matrix((np.ones(len(selected)),(selected[:,0],selected[:,1])),shape=(len(ids),len(ids))).tocsr()
        groups,labels=connected_components(graph,directed=False)
    else:
        groups,labels=0,np.empty(0,dtype=int)
    node_group=np.full(len(coords),-1,dtype=int); node_group[ids]=labels
    ends=np.flatnonzero(degrees<=1)
    node_group[ends]=groups+np.arange(len(ends))
    positions=[]; node_radius=[]
    for i in range(groups):
        members=ids[labels==i]
        # 节点位置按半径平方加权，节点半径取簇内中位数。
        weights=radii[members]**2
        positions.append(np.average(coords[members],axis=0,weights=weights))
        node_radius.append(np.median(radii[members]))
    positions.extend(coords[ends]); node_radius.extend(radii[ends])
    visited=set(); chains=[]; pruned=0

    def edge(a,b): return (min(a,b),max(a,b))

    def trace(start,nxt):
        chain=[start]; previous=start; current=nxt
        visited.add(edge(start,nxt))
        while True:
            chain.append(current)
            if node_group[current]>=0 or current==start:
                break
            options=[q for q in adjacency[current] if q!=previous]
            if not options: break
            following=options[0]
            if edge(current,following) in visited: break
            visited.add(edge(current,following))
            previous,current=current,following
        return chain

    def append(chain):
        nonlocal pruned
        xyz=coords[chain].copy(); radius=radii[chain].copy()
        a,b=node_group[chain[0]],node_group[chain[-1]]
        if a>=0:
            xyz[0]=positions[a]; radius[0]=node_radius[a]
        if b>=0:
            xyz[-1]=positions[b]; radius[-1]=node_radius[b]
        length=float(np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum()*spacing)
        if a==b and a>=0 and length<.10: return
        if (degrees[chain[0]]==1 or degrees[chain[-1]]==1) and length<min_leaf_mm:
            pruned+=1; return
        if len(xyz)<2 or length==0: return
        # 平滑时锁住共享端点，保留原有 60 μm 短末梢剪枝规则。
        if len(xyz)>3:
            smooth=ndimage.gaussian_filter1d(xyz,1.,axis=0,mode='nearest')
            blend=np.minimum(np.minimum(np.arange(len(xyz)),np.arange(len(xyz))[::-1])/3.,1.)
            xyz=xyz+(smooth-xyz)*blend[:,None]
            radius=ndimage.gaussian_filter1d(radius,1.,mode='nearest')
            if a>=0: radius[0]=node_radius[a]
            if b>=0: radius[-1]=node_radius[b]
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
        unique=np.r_[True,np.diff(arc)>1e-8]
        xyz,radius,arc=xyz[unique],radius[unique],arc[unique]
        if len(arc)<2: return
        # 采样间距不大于 0.4 个体素；半径按相同弧长插值。
        at=np.linspace(0,arc[-1],max(2,int(np.ceil(arc[-1]/.4))+1))
        samples=np.column_stack([np.interp(at,arc,xyz[:,i]) for i in range(3)])
        chains.append((samples,np.interp(at,arc,radius)))

    for start in np.flatnonzero(node_group>=0):
        for nxt in adjacency[start]:
            if edge(start,nxt) not in visited: append(trace(int(start),nxt))
    # Preserve closed loops with no junctions or endpoints.
    for a,b in pairs:
        if edge(a,b) not in visited: append(trace(int(a),int(b)))
    if not chains: raise ValueError('No usable centerline paths')
    return chains,dict(paths=len(chains),pruned_short_leaves=pruned,junction_clusters=groups,
                       source_skeleton_points=len(coords),minimum_leaf_mm=min_leaf_mm)


def sampled_support_radius(mask,coords,spacing,*,chunk=48,halo=16):
    """Sample bounded support radii with slab EDT to avoid multi-GB index arrays."""
    # EDT 返回掩膜内部到最近背景体素的距离；乘 spacing 转换为毫米。
    # 保留原实现的 48 层分块和 16 层重叠，当前数据最大原始半径为 0.28 mm。
    result=np.empty(len(coords),dtype=float)
    for start in range(0,mask.shape[0],chunk):
        stop=min(start+chunk,mask.shape[0]); left=max(0,start-halo); right=min(mask.shape[0],stop+halo)
        selected=np.flatnonzero((coords[:,0]>=start)&(coords[:,0]<stop))
        if not len(selected): continue
        distance=ndimage.distance_transform_edt(mask[left:right])
        local=coords[selected].copy(); local[:,0]-=left
        result[selected]=distance[tuple(local.T)]*spacing
    return result

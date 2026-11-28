"""VesselVio Lee thinning and the sparse implementation of the native segment graph."""
import igraph as ig
import numpy as np
from numba import njit
from library import lee94, graph_processing as graphs, feature_extraction as features


@njit(cache=False)
def skeleton(volume, points):
    orient=lee94.init_filters();lut=lee94.load_Euler_LUT();octants,members=lee94.load_octree();sets=lee94.load_o_sets()
    pts=points
    while True:
        before=len(pts)
        for direction in orient:
            boundary,ids=lee94.is_simple_point(volume,pts,direction,lut,lee94.E_octant,octants,members,sets)
            _,ids=lee94.set_zero(volume,boundary,ids,octants,members,sets)
            keep=np.ones(len(pts),np.bool_);keep[ids]=False;pts=pts[keep]
        if len(pts)==before:return pts


def build_graph(pts,shape,radii):
    g=ig.Graph(n=len(pts));g.vs["v_coords"]=pts;g.vs["v_radius"]=radii;g.vs["vis_radius"]=radii
    ids=np.ravel_multi_index(pts.T,shape);shift=graphs.orientations()@np.array([shape[1]*shape[2],shape[2],1])
    edges=[]
    for k in range(0,len(pts),30000):
        target=ids[k:k+30000,None]+shift;loc=np.searchsorted(ids,target);loc=np.minimum(loc,len(ids)-1)
        a,b=np.where((ids[loc]==target)&(loc>0));edges.extend(zip((a+k).tolist(),loc[a,b].tolist()))
    g.add_edges(edges);graphs.g=g;graphs.clique_filter_input(g)
    resolution=np.ones(3);graphs.filter_input(g,0,resolution)
    if g.ecount() == 0:
        return g
    features.feature_input(g,resolution,"benchmark",image_dim=3,centerline_smoothing=True,reduce_graph=True)
    return g

"""Export the native segmentation surface, VesselVio graph and physical branch diameters."""
import csv
import warnings

import numpy as np
import pyvista as pv
from library import volume_processing as volumes
from library.radii_corrections import table_generation

from .sections import interp_path, section_radii, unit
from .topology import build_graph, skeleton
from .votes import STEP

def touches_face(mask):
    return any(np.any(np.take(mask, edge, axis=axis)) for axis in range(3) for edge in (0, -1))


def write_geometry(out, mask, labels, center):
    # The original datasets have an empty border. Pad tight user-supplied grids
    # when needed so thinning and the 0.5 isosurface also have exterior voxels.
    pad = int(touches_face(mask))
    work_mask = np.pad(mask, 1) if pad else mask
    work_center = center - pad * STEP
    image = pv.ImageData(dimensions=work_mask.shape, spacing=(STEP,)*3, origin=work_center)
    image.point_data["mask"] = np.asarray(work_mask, dtype=np.uint8).ravel(order="F")
    wall = image.contour([.5], scalars="mask", method="flying_edges", compute_normals=False)
    wall.clear_data()
    wall.save(out/"vessel_surface.vtp")
    triangles = wall.n_cells
    del image, wall

    vol = np.array(work_mask.T, order="C", dtype=np.uint8, copy=True)
    foreground = np.argwhere(vol).copy(order="C")
    input_count = len(foreground)
    points = skeleton(vol, foreground) if input_count else np.empty((0, 3), dtype=np.int64)
    vol[tuple(foreground.T)] = 1
    del foreground
    graph = None
    if len(points):
        radii = volumes.radii_calc(vol, points, table_generation())
        graph = build_graph(points, vol.shape, radii)
    del vol
    if graph is None or graph.ecount() == 0:
        metadata = write_empty(out)
    else:
        metadata = write_graph(out, graph, mask, labels, center, pad)
    return dict(**metadata, skeleton_points=len(points), mesh_triangles=triangles)


def write_empty(out):
    pv.PolyData().save(out/"vascular_graph.vtp")
    pts = np.empty((0, 3))
    idx = np.empty(0, dtype=np.int64)
    vals = np.empty(0)
    np.savez_compressed(out/"native_graph.npz", xyz=pts, tangent=pts, offsets=[0], arc=vals,
                        nodes=pts, uv=np.empty((0, 2), dtype=np.int64), degree=idx, branch=idx,
                        mask_component=idx, source_length_mm=vals, source_radius_mm=vals,
                        section_radii_mm=np.empty((0, 16), dtype=np.float32),
                        diameter_um=vals, branch_diameter_um=vals)
    write_table(out, [], [], [], [])
    return dict(branches=0, nodes=0, graph_components=0)


def write_table(out, uv, lengths, diameters, components):
    with (out/"branches.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["branch_id", "node_u", "node_v", "length_mm", "apparent_diameter_um", "mask_component"])
        for index, ((u, v), length, diameter, group) in enumerate(zip(uv, lengths, diameters, components, strict=True)):
            writer.writerow([index, u, v, length, diameter, group])


def write_graph(out, graph, mask, labels, center, pad):
    uv = np.asarray(graph.get_edgelist(), dtype=np.int64).reshape(-1, 2)
    nodes = center + (np.asarray(graph.vs["v_coords"], dtype=float)[:, ::-1] - pad) * STEP
    degree = np.asarray(graph.degree())
    lengths = np.asarray(graph.es["length"]) * STEP
    source_radius = np.asarray(graph.es["radius_avg"]) * STEP
    paths, arcs = [], []
    for raw, (u, v) in zip(graph.es["coords_list"], uv, strict=True):
        points = center + STEP * (np.asarray(raw, dtype=float) - pad)
        direct = np.linalg.norm(points[0]-nodes[u]) + np.linalg.norm(points[-1]-nodes[v])
        reverse = np.linalg.norm(points[0]-nodes[v]) + np.linalg.norm(points[-1]-nodes[u])
        if reverse < direct:
            points = points[::-1]
        np.testing.assert_allclose(points[[0, -1]], nodes[[u, v]], atol=4e-5)
        length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
        path = interp_path(points, max(3, 1+int(np.ceil(length/STEP))))
        paths.append(path)
        arcs.append(np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    tangent = unit(np.concatenate([np.gradient(path, axis=0) for path in paths]))
    xyz, arc = np.vstack(paths), np.concatenate(arcs)
    offsets = np.r_[0, np.cumsum([len(path) for path in paths], dtype=np.int64)]
    branch = np.repeat(np.arange(len(uv)), np.diff(offsets))
    ij = np.rint((xyz-center)/STEP).astype(np.int64)
    valid = np.all((ij >= 0) & (ij < np.asarray(mask.shape)), axis=1)
    local_labels = np.zeros(len(ij), dtype=np.int32)
    local_labels[valid] = labels[tuple(ij[valid].T)]
    components = np.asarray([np.bincount(k[k > 0]).argmax() if np.any(k > 0) else 0
                             for k in np.split(local_labels, offsets[1:-1])])
    # The original normal-plane estimate interpolates a numeric 0/1 mask.
    rr = section_radii(mask, xyz, tangent, center=center)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        diameter = 1000 * np.nanmedian(rr + np.roll(rr, 8, axis=1), axis=1)
    medians = []
    for i, ((u, v), lo, hi) in enumerate(zip(uv, offsets[:-1], offsets[1:], strict=True)):
        s = arc[lo:hi]
        margin = max(2*STEP, source_radius[i])
        near_branch = ((degree[u] > 2) & (s < margin)) | ((degree[v] > 2) & (s[-1] - s < margin))
        values = diameter[lo:hi][~near_branch & np.isfinite(diameter[lo:hi])]
        medians.append(float(np.median(values)) if len(values) else 2000 * source_radius[i])
    np.savez_compressed(out/"native_graph.npz", xyz=xyz, arc=arc, offsets=offsets, branch=branch,
                        tangent=tangent, uv=uv, nodes=nodes, degree=degree, mask_component=components,
                        source_length_mm=lengths, source_radius_mm=source_radius,
                        section_radii_mm=rr.astype("f4"), diameter_um=diameter, branch_diameter_um=medians)
    lines = pv.CellArray.from_irregular_cells(np.split(np.arange(len(xyz)), offsets[1:-1]))
    mesh = pv.PolyData(xyz, lines=lines)
    mesh.cell_data["branch_id"] = np.arange(len(uv))
    mesh.cell_data["node_u"], mesh.cell_data["node_v"] = uv.T
    mesh.cell_data["length_mm"] = lengths
    mesh.cell_data["apparent_diameter_um"] = np.asarray(medians)
    mesh.point_data["section_diameter_um"] = diameter
    mesh.field_data["node_xyz_mm"] = nodes
    mesh.save(out/"vascular_graph.vtp")
    write_table(out, uv, lengths, medians, components)
    return dict(branches=len(uv), nodes=len(nodes), graph_components=len(graph.connected_components()))

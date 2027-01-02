"""Directional ULM maps from all cached positions, independent of the playback camera."""
from __future__ import annotations

import io
import json
import math

import numpy as np
from .directions import unit_vector, axis_name


def defaults(xyz, axes):
    sample = xyz[::max(1, len(xyz)//100000)]
    lo, hi = np.percentile(sample, [.5, 99.5], axis=0)
    extent = max(float(max(hi-lo)), .001)
    settings = dict(bin_um=float(f"{extent*2:.3g}"), minimum=2, limit=4,
                    depth_down=len(axes)==3, offset=[0.]*len(axes))
    if len(axes)==3:
        settings.update(thickness=float(f"{max(.001, min((hi-lo)[:2])/3):.4g}"),
                        x=list(np.linspace(hi[0], lo[0], 7)[1::2]),
                        y=list(np.linspace(hi[1], lo[1], 7)[1::2]))
    return settings


def _groups(xyz, ids, minimum, axis, hues=None):
    """Inputs are in frame order. Stable grouping retains that order across acquisitions."""
    order = np.argsort(ids, kind="stable")
    ordered = ids[order]
    first = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1])+1]
    last = np.r_[first[1:]-1, len(order)-1]
    length = last-first+1
    direction = np.empty(len(first), "i1")
    for begin in range(0,len(first),250000):
        q=slice(begin,begin+250000)
        delta=xyz[order[last[q]]].astype(float)-xyz[order[first[q]]]
        if hues is None:
            direction[q]=np.sign(np.sum(delta*axis,axis=1))
        else:
            code=hues[order[first[q]]]
            direction[q]=np.where(code==0,1,np.where(code==1,-1,0))
    long_enough = length >= minimum
    select = long_enough & (direction != 0)
    stats = dict(total_tracks=len(first), short=int((~long_enough).sum()),
                 zero_vertical_displacement=int((long_enough & (direction == 0)).sum()),
                 directional_tracks=int(select.sum()), input_positions=len(xyz))
    if hues is not None:
        stats["uncertain"]=stats.pop("zero_vertical_displacement")
    elif not np.allclose(axis,np.eye(len(axis))[-1],rtol=0,atol=1e-10):
        stats["zero_axis_displacement"]=stats.pop("zero_vertical_displacement")
    if not select.any():
        raise ValueError("No tracks meet the length and direction criteria. Try a lower minimum.")
    mask = np.repeat(select, length)
    group = np.repeat(np.arange(select.sum(), dtype=np.int64), length[select])
    return xyz[order[mask]], group, direction[select], stats


def compute(xyz, ids, axes, settings, source="", progress=lambda s: None, *, hues=None):
    """One vote per distinct track per spatial bin. Store both directions before subtraction."""
    dims = len(axes)
    if dims not in (2, 3) or ids.ndim != 1 or xyz.shape != (len(ids), dims) or not len(ids):
        raise ValueError("Expected one track ID per planar or spatial position.")
    if not np.isfinite(xyz).all():
        raise ValueError("The input contains non-finite coordinates.")
    offset = np.asarray(settings["offset"], dtype=float)
    step = float(settings["bin_um"]) / 1000.
    minimum, limit = int(settings["minimum"]), int(settings["limit"])
    if (offset.shape != (dims,) or not np.isfinite(offset).all() or
            not np.isfinite(step) or step <= 0 or minimum < 2 or limit < 1):
        raise ValueError("Check the coordinate offsets, pixel size, track minimum and colour limit.")
    if dims == 3:
        thickness = float(settings["thickness"])
        columns = [list(settings["y"]), list(settings["x"]), list(settings.get("z", []))]
        if not math.isfinite(thickness) or thickness <= 0:
            raise ValueError("Enter a positive slab thickness.")
        if (not any(columns) or max(map(len, columns)) > 8 or
                any(not math.isfinite(c) for column in columns for c in column)):
            raise ValueError("Enter up to eight finite centres per axis. At least one plane is required.")
    else:
        columns = [[None]]
    progress("Grouping tracks in acquisition frame order…")
    axis=unit_vector(settings.get("direction_axis",np.eye(dims)[-1]),dims)
    if hues is not None and (dims!=3 or hues.shape!=ids.shape):
        raise ValueError("Direction labels do not match the recording.")
    xyz, group, direction, stats = _groups(xyz, ids, minimum,axis,hues)
    # (horizontal, vertical, normal) for XZ, YZ and XY respectively.
    planes=[(0,2,1),(1,2,0),(0,1,2)] if dims==3 else [(0,1,None)]
    # The physical lattice is anchored at the data origin. Translating the labels
    # cannot change the bin membership of a fixed set of samples.
    # Work in micrometres for membership. Rounding a converted millimetre step
    # can move a position exactly on an edge into the preceding bin.
    def bins(values):
        return np.floor(values.astype(float) * 1000. / float(settings["bin_um"]))

    lower = bins(xyz.min(0))
    upper = bins(xyz.max(0))
    shape = upper-lower+1
    if np.any(np.abs(lower) > 2**52) or np.any(np.abs(upper) > 2**52):
        raise ValueError("Increase pixel size for this coordinate range.")
    cells = sum(len(col)*shape[planes[i][0]]*shape[planes[i][1]] for i,col in enumerate(columns))
    if not math.isfinite(cells) or cells > 48_000_000:
        recommended = settings["bin_um"] * math.sqrt(cells / 45_000_000)
        raise ValueError(f"These grids are too large for the map preview. Try at least {recommended:.3g} µm per pixel or fewer planes.")
    lower = lower.astype(np.int64)
    shape = shape.astype(np.int64)
    grids = {}
    meta = dict(schema="ulmvis-direction-map-1", source=source, axes=list(axes), settings=settings,
                units="mm", counts=stats, direction="sign of endpoint displacement on direction_axis", direction_axis=axis.tolist(),
                rule="One vote per track per bin containing a cached sample. No line filling.",
                display=settings.get("metric","Net"), legacy=settings.get("legacy",False), panels=[])
    if hues is not None:
        meta["direction"]="Recorded reference-axis track direction excluding uncertain observations"
    for i,column in enumerate(columns):
        u,v,norm_axis=planes[i]
        for row,centre in enumerate(column):
            j = len(meta["panels"])+1
            progress(f"Counting distinct tracks in plane {j} of {sum(map(len, columns))}…")
            if dims == 3:
                # Compare in float64 to avoid moving a boundary at large offsets.
                lo = centre-thickness/2
                hi = centre+thickness/2
                depth = xyz[:,norm_axis].astype(float)+offset[norm_axis]
                take = (depth >= lo) & (depth < hi)
                del depth
            else:
                take = slice(None)
            width,height = int(shape[u]),int(shape[v])
            n = width*height
            if n*len(direction) >= 2**63:
                raise ValueError("Too many track and pixel combinations. Increase the pixel size.")
            col = bins(xyz[take,u]).astype(np.int64)-lower[u]
            line = bins(xyz[take,v]).astype(np.int64)-lower[v]
            pairs = np.unique(group[take]*n + line*width + col)
            sign = direction[pairs//n]
            pixels = pairs % n
            key = f"plane_{j:02d}"
            for suffix,s in (("negative",-1),("positive",1)):
                grid = np.bincount(pixels[sign==s], minlength=n).reshape(height,width)
                grids[key+"_"+suffix] = grid.astype(np.uint32)
            x0,z0 = lower[u]*step+offset[u],lower[v]*step+offset[v]
            panel = dict(key=key, column=i, row=row, horizontal=axes[u], vertical=axes[v],
                         extent_mm=[x0,x0+width*step,z0,z0+height*step],
                         positions=len(col), track_bin_pairs=len(pairs))
            if dims==3:
                panel.update(normal=axes[norm_axis], centre_mm=centre, interval_mm=[lo,hi])
            meta["panels"].append(panel)
    if not any(p["positions"] for p in meta["panels"]):
        raise ValueError("All slabs are empty. Check the centres, offsets and thickness.")
    return meta, grids


def render(meta, grids):
    """Render signed counts. Raw counts always remain available in the NPZ."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.ticker import MaxNLocator

    panels = meta["panels"]
    settings = meta["settings"]
    limit = settings["limit"]
    columns = sorted({p["column"] for p in panels})
    rows = max(p["row"] for p in panels)+1
    fg, muted = "#eeeeee", "#b2b8c3"
    colours = LinearSegmentedColormap.from_list("direction", [
        (0., "#18c9ff"), (.13, "#1837ff"), (.25, "#1635ce"), (.375, "#061031"),
        (.5, "#000000"), (.625, "#321308"), (.75, "#cf3319"), (.875, "#ff6919"), (1., "#ffcd19")],
        N=1025)
    mode=meta.get("display","Net")
    legacy=meta.get("legacy",False)
    signed=mode=="Net"
    if not signed:
        colours="magma" if mode=="Balanced" else "gray"
    norm = Normalize(-limit if signed else 0, limit, clip=True)
    panels_axes=[]
    width = 5.75*len(columns) if len(columns)>1 else 7.4
    height = 5.3*rows+2.18
    fig = Figure(figsize=(width,height),dpi=180,facecolor="black")
    FigureCanvasAgg(fig)
    fig.subplots_adjust(left=.78/width, right=1-.34/width, bottom=1.65/height,
                        top=1-.58/height, hspace=.36, wspace=.23)
    for panel in panels:
        k=panel["key"]
        pos=grids[k+"_positive"].astype(np.int64)
        neg=grids[k+"_negative"].astype(np.int64)
        if signed:
            diff=neg-pos if legacy else pos-neg
        elif mode=="Total":
            diff=pos+neg
        elif mode=="Balanced":
            diff=np.where(pos==neg,pos+neg,0)
        else:
            diff=pos if mode=="Positive" else neg
        ax=fig.add_subplot(rows,len(columns),panel["row"]*len(columns)+columns.index(panel["column"])+1)
        im=ax.imshow(diff,origin="lower",extent=panel["extent_mm"],interpolation="nearest",
                     cmap=colours,norm=norm,aspect="equal",resample=False)
        panels_axes.append((panel,ax))
        if settings.get("limits"):
            limits=settings["limits"]
            ax.set_xlim(limits[list(meta["axes"]).index(panel["horizontal"])])
            ax.set_ylim(limits[list(meta["axes"]).index(panel["vertical"])])
        if settings["depth_down"] and panel["vertical"]==meta["axes"][-1]:
            ax.invert_yaxis()
        ax.set_facecolor("black")
        ax.set_xlabel(panel["horizontal"]+" (mm)",color=muted)
        ax.set_ylabel(panel["vertical"]+" (mm)",color=muted)
        for axis in (ax.xaxis,ax.yaxis):
            axis.set_major_locator(MaxNLocator(6,steps=[1,2,2.5,5,10]))
        ax.tick_params(colors=muted,direction="in",labelsize=9)
        for side,spine in ax.spines.items():
            spine.set_visible(side in ("left","bottom"))
            spine.set_color("#888d96")
            spine.set_linewidth(.55)
        title=(f"{panel['normal']} = {panel['centre_mm']:.4g} mm" if "normal" in panel else "All frames")
        ax.set_title(title,color=fg,fontsize=12,weight="bold",pad=9)
        if not panel["positions"]:
            ax.text(.5,.5,"No tracks in this slab",ha="center",color=muted,transform=ax.transAxes)
    vertical=axis_name(meta["direction_axis"],meta["axes"])
    left,right=("+","−") if legacy else ("−","+")
    cax=fig.add_axes([.24,.81/height,.52,.095/height])
    bar=fig.colorbar(im,cax=cax,orientation="horizontal",ticks=[-limit,0,limit] if signed else [0,limit])
    bar.ax.set_xticklabels([f"≥ {limit} toward {left}","0",f"≥ {limit} toward {right}"] if signed else ["0",f"≥ {limit}"])
    bar.ax.tick_params(colors=fg,labelsize=9,length=2)
    bar.outline.set_edgecolor("#777777")
    fig.text(.5,1.00/height,f"{mode} directional tracks per bin   ·   Axis {vertical}",ha="center",color=fg,fontsize=11)
    slab=(f"{settings['thickness']:g} mm slabs   ·   " if len(meta["axes"])==3 else "")
    details=slab+f"{settings['bin_um']:g} µm pixels   ·   At least {settings['minimum']} positions per track"
    if "uncertain" in meta["counts"]:details+=f"   ·   {meta['counts']['uncertain']:,} uncertain excluded"
    fig.text(.5,.36/height,details,ha="center",color=muted,fontsize=9)
    note=settings.get("note","")
    if note:
        fig.text(.5,.15/height,note,ha="center",color=muted,fontsize=8)
    buf=io.BytesIO()
    fig.savefig(buf,format="png",facecolor="black")
    for p,ax in panels_axes:
        left,bottom,width,height=ax.get_position().bounds
        p["preview_box"]=[left,1.-bottom-height,left+width,1.-bottom]
        p["preview_limits"]=[*ax.get_xlim(),*ax.get_ylim()]
    fig.clear()
    return buf.getvalue()


def save_counts(path, meta, grids):
    with open(path,"wb") as f:
        np.savez_compressed(f,metadata_json=json.dumps(meta,ensure_ascii=False),**grids)

"""Multiscale Jerman response used by the sqrt-vote reconstruction."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit, prange, get_num_threads
from ulm_parallel import available_bytes
from scipy import ndimage

SCALES = (1, 2, 3, 4)
TAU = 0.75


@njit(parallel=True, cache=True)
def transverse_curvatures(xx, xy, xz, yy, yz, zz):
    """Bright tubes use the negative of the two largest eigenvalues by magnitude."""
    second = np.zeros(xx.size, np.float32)
    third = np.zeros(xx.size, np.float32)
    for i in prange(xx.size):
        a, b, c = np.float64(xx[i]), np.float64(xy[i]), np.float64(xz[i])
        d, e, f = np.float64(yy[i]), np.float64(yz[i]), np.float64(zz[i])
        neg_trace = -(a + d + f)
        if neg_trace <= 0:
            continue
        minor_sum = a * d + a * f + d * f - b*b - c*c - e*e
        neg_det = a*e*e + f*b*b + d*c*c - a*d*f - 2*b*c*e
        if (minor_sum <= 0 and neg_det == 0) or (minor_sum > 0 and neg_trace*minor_sum < neg_det):
            continue
        mean = -neg_trace / 3
        u, v, w = a - mean, d - mean, f - mean
        p = math.sqrt((u*u + v*v + w*w + 2*(b*b + c*c + e*e)) / 6)
        if p > 0:
            half_det = (u*v*w + 2*b*c*e - u*e*e - v*c*c - w*b*b) / (2*p*p*p)
            angle = math.acos(max(-1.0, min(1.0, half_det))) / 3
            hi = mean + 2*p*math.cos(angle)
            lo = mean + 2*p*math.cos(angle + 2*math.pi/3)
            mid = 3*mean - hi - lo
        else:
            lo, mid, hi = mean, mean, mean
        if abs(lo) > abs(hi) and abs(lo) >= abs(mid):
            lo, hi = hi, lo
        elif abs(mid) > abs(hi) and abs(mid) >= abs(lo):
            mid, hi = hi, mid
        if abs(lo) > abs(mid):
            lo, mid = mid, lo
        if mid <= -1e-4:
            second[i] = -mid
        if hi <= -1e-4:
            third[i] = -hi
    return second, third


# Parallel slabs already occupy the CPU budget. This specialization releases
# the GIL and never starts a nested Numba team (including on workqueue builds).
_serial_curvatures = njit(nogil=True, cache=True)(transverse_curvatures.py_func)


def hessian(volume, sigma):
    smooth = ndimage.gaussian_filter(volume, float(sigma), radius=int(3*sigma), mode="nearest")
    result = []
    for axis in range(3):
        first = np.gradient(smooth, axis=axis)
        for other in range(axis, 3):
            result.append(np.gradient(first, axis=other) * sigma**2)
    return result


def slab_curvatures(votes, scale, start, stop, clip, sqrt_density=False, kernel=transverse_curvatures):
    halo = 3*scale + 2
    left = max(0, start - halo)
    right = min(len(votes), stop + halo)
    local = votes[left:right].astype(np.float32)
    np.minimum(local, clip, out=local)
    local /= clip
    if sqrt_density:
        np.sqrt(local, out=local)
    core = slice(start - left, stop - left)
    fields = [field[core].ravel() for field in hessian(local, scale)]
    l2, l3 = kernel(*fields)
    shape = (stop-start, *votes.shape[1:])
    return l2.reshape(shape), l3.reshape(shape)


def response(second, third, global_max):
    rho = np.maximum(third, TAU * global_max)
    ratio = np.divide(second, rho, out=np.zeros_like(second), where=rho > 0)
    score = 27 * ratio**2 * (1-ratio) / (1+ratio)**3
    score[ratio >= 0.5] = 1.0
    score[(third <= 0) | (second <= 0)] = 0.0
    return score


def input_histogram(votes):
    highest = int(votes.max())
    hist = np.zeros(highest+1, np.int64)
    for start in range(0, len(votes), 12):
        hist += np.bincount(votes[start:start+12].ravel().astype(np.intp), minlength=len(hist))
    high_values = np.arange(highest//2+1, highest+1)
    tail = np.repeat(high_values, hist[high_values])
    return hist, float(np.percentile(tail, 90))


def _active_window(votes, scale, start, stop):
    # Two derivatives enlarge the finite Gaussian support by two samples.
    # Keep two more zero samples at a cropped face so np.gradient never takes
    # a one-sided difference inside that support. True image faces stay intact.
    halo = 3 * scale + 2
    block = votes[max(0, start-halo):stop+halo]
    plane = np.any(block, axis=0)
    if not plane.any():
        return None

    def extent(active):
        indices = np.flatnonzero(active)
        return slice(max(0, int(indices[0])-halo-2), int(indices[-1])+halo+3)

    return extent(plane.any(axis=1)), extent(plane.any(axis=0))


def _slab_workers(shape, count):
    # Budget for six derivatives, smoothing, gradients, eigenvalues and temporaries.
    plane = int(shape[1]) * int(shape[2])
    cost = 64 * plane * (32 + 2 * (3 * max(SCALES) + 2))
    reserve = 2 * 1024**3 + 8 * plane * int(shape[0])
    return max(1, min(6, count, get_num_threads(), (available_bytes()-reserve)//max(1, cost)))


def enhance(votes, result, directory, clip, sqrt_density):
    maxima = []
    slabs = [(a, min(a+32,len(votes))) for a in range(0,len(votes),32)]
    with TemporaryDirectory(dir=directory, prefix="hessian_work_") as scratch, ExitStack() as files:
        maps = []
        for i in (2, 3):
            mapped = np.memmap(Path(scratch)/f"lambda{i}.bin", mode="w+", dtype="f4", shape=votes.shape)
            files.callback(mapped._mmap.close)
            maps.append(mapped)
        workers = _slab_workers(votes.shape, len(slabs))
        print(f"Jerman slab workers: {workers}", flush=True)
        kernel = _serial_curvatures if workers > 1 else transverse_curvatures
        # ExitStack joins all workers before closing either mapped file on error.
        pool = files.enter_context(ThreadPoolExecutor(workers))
        for scale in SCALES:
            tic = perf_counter()

            def measure(slab):
                start, stop = slab
                window = _active_window(votes, scale, start, stop)
                if window is None:
                    return None, 0.
                y, z = window
                region = (slice(start, stop), y, z)
                l2, l3 = slab_curvatures(votes[:, y, z], scale, start, stop, clip, sqrt_density, kernel)
                maps[0][region] = l2
                maps[1][region] = l3
                return region, float(l3.max())

            # Finish the full scale before computing its single global threshold.
            measured = list(pool.map(measure, slabs))
            peak = max(value for _, value in measured)

            def update(region):
                if region is not None:
                    value = response(maps[0][region], maps[1][region], peak)
                    np.maximum(result[region], value, out=result[region])

            list(pool.map(update, [region for region, _ in measured]))
            result.flush()
            maxima.append(peak)
            print(f"sigma {scale} voxels complete; global curvature {peak:.6g}, {perf_counter()-tic:.1f} s", flush=True)
    peak = float(result.max())
    if peak <= 0:
        return maxima, peak
    for start, stop in slabs:
        section = result[start:stop]
        section /= peak
        section[section < 0.01] = 0
    return maxima, peak

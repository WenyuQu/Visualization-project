"""Trajectory-median 3D speed and the fixed display scale shared by all looks."""
import numpy as np
from numba import njit

STOPS=np.array([0.,12.,22.,31.,40.])
COLOURS=np.array([[61,98,182],[38,150,210],[70,204,176],[223,205,110],[255,207,62]],dtype=np.uint8)
UNKNOWN=np.array([143,145,155],dtype=np.uint8)
NO_SPEEDS=np.empty(0,np.float32)


@njit(cache=True,nogil=True)
def fill_medians(rows,frames,hz,table):
    # In reverse time the first observation of each ID is its last. Walk its
    # verified in-file predecessor chain once, using 3D positions in millimetres.
    steps=np.empty(len(frames)-1,np.float64)
    for f in range(len(frames)-2,-1,-1):
        for i in range(frames[f],frames[f+1]):
            uid=rows[i]['uid'];n=int(rows[i]['span'])-1
            if uid<0 or uid>=len(table) or n<0:raise ValueError('Invalid track identity or span')
            if not n or np.isfinite(table[uid]):continue
            if n>f:raise ValueError('Track span exceeds its recorded frame interval')
            idx=i
            for j in range(n):
                prev=rows[idx]['prev']
                if not (frames[f-j-1]<=prev<frames[f-j]) or rows[prev]['uid']!=uid:
                    raise ValueError('Speed requires consecutive observations of the same track')
                a,b=rows[idx]['p'],rows[prev]['p']
                x=np.float64(a[0])-b[0];y=np.float64(a[1])-b[1];z=np.float64(a[2])-b[2]
                steps[j]=(x*x+y*y+z*z)**.5*hz
                idx=prev
            if rows[idx]['prev']!=-1:raise ValueError('Inconsistent track span')
            if n==1:median=steps[0]
            elif n==2:median=(steps[0]+steps[1])*.5
            else:median=np.median(steps[:n])
            table[uid]=median


class TrackSpeeds:
    def __init__(self):
        self.root=None
        self.values=None
        self.loaded=set()

    def for_source(self,data):
        block=getattr(data,'file_number',0)
        root=getattr(data,'full_dataset',data)
        if root is not self.root:
            if 'speeds' in root.meta:
                self.values=np.load(root.folder/root.meta['speeds']['file'],mmap_mode='r')
                self.root=root
                self.loaded={0}
                return self.values
            self.values=np.full((data.meta['blocks']+1)*100000,np.nan,np.float32)
            self.loaded.clear()
            self.root=root
        if 0 not in self.loaded and block not in self.loaded:
            fill_medians(data.rows,data.frames,data.meta['source_hz'],self.values)
            self.loaded.add(block)
        return self.values


@njit(inline='always')
def speed_code(v):
    # Zero is unknown. Codes 1..1001 include measured zero and the saturated endpoint.
    if not np.isfinite(v):return 0
    return 1+round(1000*min(1.,v/STOPS[-1]))


@njit(inline='always')
def ramp_channel(t,c):
    if not np.isfinite(t):return float(UNKNOWN[c])
    v=max(0.,min(1.,t))*STOPS[-1]
    for i in range(1,len(STOPS)):
        if v<=STOPS[i]:
            w=(v-STOPS[i-1])/(STOPS[i]-STOPS[i-1])
            return (1.-w)*COLOURS[i-1,c]+w*COLOURS[i,c]
    return float(COLOURS[-1,c])


@njit(inline='always')
def pooled_channel(slow,fast,unknown,c):
    known=slow+fast
    weight=unknown/max(1.e-12,known+unknown)
    return (1.-weight)*ramp_channel(fast/max(1.e-12,known),c)+weight*UNKNOWN[c]


def shader_source(path):
    # D3DCompile receives one in-memory source. Both D3D pipelines and the UI
    # take their stops and colours from the same table as the CPU renderer.
    entries=','.join('float3(%d,%d,%d)'%tuple(rgb) for rgb in COLOURS)
    stops=','.join(f'{v/STOPS[-1]:.9f}' for v in STOPS)
    header=(f'static const float speedStops[{len(STOPS)}]={{{stops}}};\n'
            f'static const float3 speedRGB[{len(STOPS)}]={{{entries}}};\n'
            +'static const float3 unknownRGB=float3(%d,%d,%d);\n'%tuple(UNKNOWN))
    return header.encode('ascii')+(path.parent/'speed_colour.hlsl').read_bytes()+b'\n'+path.read_bytes()

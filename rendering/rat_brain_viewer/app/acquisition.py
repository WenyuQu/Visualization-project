"""Index the original observations by acquisition file while sharing their geometry."""
from copy import copy
import json
from pathlib import Path
import re

import numpy as np
from numba import njit

from renderer import HERE


@njit(cache=True,nogil=True)
def index_files(rows,offsets):
    # Stable partition: each file retains the original frame/tile rendering order.
    cursor=offsets[:-1].copy()
    order=np.empty(len(rows),np.int32)
    for i in range(len(rows)):
        block=int(rows[i]['uid']//100000)-1
        if block<0 or block>=len(cursor) or cursor[block]>=offsets[block+1]:
            raise ValueError('Track identity is outside its declared acquisition.')
        order[cursor[block]]=i
        cursor[block]+=1
    if not np.array_equal(cursor,offsets[1:]):
        raise ValueError('Acquisition counts differ from the packed data.')
    return order


def filenames(meta):
    names=meta.get('acquisition_files')
    if names is None:
        # Older installations packed the same block IDs without embedding the names.
        for path in (meta.get('source_manifest'),HERE.parent/'reconstruction.json'):
            if path and Path(path).is_file():
                report=json.loads(Path(path).read_text(encoding='utf-8-sig'))
                entries=report if isinstance(report,list) else report['blocks']
                if [row['block'] for row in entries]!=list(range(1,meta['blocks']+1)):
                    raise ValueError('Acquisition file order does not match the stored block IDs.')
                names=[row['file'] for row in entries]
                break
    if names is None:return ['']*meta['blocks']
    if len(names)!=meta['blocks'] or len(set(names))!=len(names):
        raise ValueError('Incomplete or duplicate acquisition filenames.')
    return list(names)


def file_clock(name):
    match=re.fullmatch(r'SL_link_(\d\d)(\d\d)(\d\d)_(\d{3})\.mat',name,re.IGNORECASE)
    if not match:return name
    h,m,s,ms=match.groups()
    return f'{h}:{m}:{s}.{ms}'


class AcquisitionSequence:
    def __init__(self,data):
        self.data=data
        self.names=filenames(data.meta)
        self.per_file=len(data.frames)-1
        self.total=len(self.names)*self.per_file
        self.hz=data.meta['source_hz']
        self.offsets=np.r_[0,np.cumsum(data.meta['counts_per_block'],dtype=np.int64)]
        if self.offsets[-1]!=len(data.rows) or self.per_file!=data.meta['source_frames']:
            raise ValueError('Acquisition dimensions disagree with the packed observations.')
        self.order=None
        self.cached_block=None
        self.cached_data=None

    def locate(self,position,ordered):
        limit=self.total if ordered else self.per_file
        if not 1<=position<=limit:raise IndexError('Playback frame outside the time axis.')
        block,local=divmod(position-1,self.per_file)
        return (block+1 if ordered else 0),local+1

    def source(self,block):
        if block==0:return self.data
        if block==self.cached_block:return self.cached_data
        if not 1<=block<=len(self.names):raise IndexError('Unknown acquisition file.')
        if self.order is None:self.order=index_files(self.data.rows,self.offsets)
        lo,hi=self.offsets[block-1:block+1]
        indices=self.order[lo:hi]
        result=copy(self.data)
        result.file_number=block
        result.single_acquisition=True
        result.full_dataset=self.data
        result.rows=np.ascontiguousarray(self.data.rows[indices])
        result.frames=np.searchsorted(indices,self.data.frames)
        result.tiles=np.searchsorted(indices,self.data.tiles).astype(np.int32)
        previous=result.rows['prev']
        linked=previous>=0
        old=previous[linked]
        local=np.searchsorted(indices,old)
        if np.any(local>=len(indices)) or not np.array_equal(indices[local],old):
            raise ValueError('A track edge refers to another acquisition file.')
        previous[linked]=local
        self.cached_block=block
        self.cached_data=result
        return result

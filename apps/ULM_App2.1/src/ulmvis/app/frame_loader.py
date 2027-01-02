"""One cache-only Qt worker, one inflight read, one replaceable pending request."""
from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter
from PySide6.QtCore import QObject,QThread,Signal,Slot
from ulmvis.data.display import Snapshot
from ulmvis.data.display_cache import DisplayCache


@dataclass(frozen=True)
class FrameLoadResult:
    generation:int
    frame_index:int
    frame:Snapshot|None
    read_seconds:float
    error:str|None


class _Reader(QObject):
    finished=Signal(object)

    @Slot(int,int,object)
    def read(self,generation:int,index:int,provider:DisplayCache)->None:
        start=perf_counter()
        try:
            frame=provider.get_frame(index)
            result=FrameLoadResult(generation,index,frame,perf_counter()-start,None)
        except Exception as error:
            result=FrameLoadResult(generation,index,None,perf_counter()-start,f"{type(error).__name__}: {error}")
        self.finished.emit(result)


class FrameLoader(QObject):
    ready=Signal(object)
    _request=Signal(int,int,object)

    def __init__(self,provider:DisplayCache,parent:QObject|None=None)->None:
        super().__init__(parent)
        self.provider=provider
        self.thread_worker=QThread(self)
        self.worker=_Reader()
        self.worker.moveToThread(self.thread_worker)
        self._request.connect(self.worker.read)
        self.worker.finished.connect(self._finished)
        self.thread_worker.finished.connect(self.worker.deleteLater)
        self._inflight:tuple[int,int]|None=None
        self._pending:tuple[int,int]|None=None
        self.closed=False
        self.requests=self.coalesced=self.completed=0
        self.thread_worker.start()

    def request(self,generation:int,index:int)->None:
        if self.closed:return
        target=generation,index
        if target in (self._inflight,self._pending):return
        self.requests+=1
        if self._inflight is not None:
            if self._pending is not None:self.coalesced+=1
            self._pending=target
        else:
            self._pending=None
            self._inflight=target
            self._request.emit(*target,self.provider)

    def cancel_pending(self)->None:
        self._pending=None

    @Slot(object)
    def _finished(self,result:FrameLoadResult)->None:
        self.completed+=1
        self._inflight=None
        if not self.closed:
            self.ready.emit(result)
            if self._pending is not None and self._inflight is None:
                target,self._pending=self._pending,None
                self.request(*target)

    def statistics(self)->dict:
        return {"requests":self.requests,"completed":self.completed,"coalesced":self.coalesced,
                "inflight":self._inflight,"pending":self._pending,"closed":self.closed,
                "worker_running":self.thread_worker.isRunning()}

    def close(self)->None:
        if not self.closed:
            self.closed=True
            self._pending=None
            self.thread_worker.quit()
            self.thread_worker.wait()
            self._inflight=None

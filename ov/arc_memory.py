"""Sample this process's dedicated and nonlocal DXGI usage on the B580."""
import ctypes as c
from threading import Event, Thread
from time import perf_counter
from uuid import UUID

ptr = c.c_void_p
uint = c.c_uint


def method(obj, index, *types):
    table = c.cast(obj, c.POINTER(c.POINTER(ptr))).contents
    return c.WINFUNCTYPE(c.c_long, ptr, *types)(table[index])


def check(hr):
    if hr < 0:
        raise OSError(f"DXGI: {hr:#x}")


class Monitor:
    def __init__(self):
        # IDXGIFactory1::EnumAdapters1, IDXGIAdapter1::GetDesc1
        self.dxgi = c.WinDLL("dxgi")
        factory = ptr()
        check(self.dxgi.CreateDXGIFactory1(UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le,
                                            c.byref(factory)))
        self.adapter = ptr()
        try:
            for i in range(16):
                obj = ptr()
                if method(factory, 12, uint, ptr)(factory, i, c.byref(obj)) < 0:
                    break
                try:
                    desc = c.create_unicode_buffer(256)
                    check(method(obj, 10, ptr)(obj, desc))
                    if "B580" in desc.value:
                        iid = UUID("645967a4-1392-4310-a798-8053ce3e93fd").bytes_le
                        check(method(obj, 0, ptr, ptr)(obj, iid, c.byref(self.adapter)))
                        break
                finally:
                    method(obj, 2)(obj)
        finally:
            method(factory, 2)(factory)
        if not self.adapter:
            raise RuntimeError("DXGI could not find Intel Arc B580")
        self.query = method(self.adapter, 14, uint, uint, ptr)
        self.stage = "init"
        self.samples = []
        self.stop = Event()
        self.thread = Thread(target=self.loop, daemon=True)
        self.start = perf_counter()
        self.sample()
        self.thread.start()

    def sample(self):
        info = (c.c_uint64 * 4)()
        data = []
        for segment in (0, 1):
            check(self.query(self.adapter, 0, segment, info))
            data.append(info[1])
        self.samples.append((round(perf_counter()-self.start, 4), self.stage, *data))
        return data

    def loop(self):
        while not self.stop.wait(0.05):
            self.sample()

    def close(self):
        self.stop.set()
        self.thread.join()
        method(self.adapter, 2)(self.adapter)

"""Round-trip 1 MiB through CUDA using only Python and the installed driver."""
import ctypes as c
import hashlib

driver = c.CDLL("libcuda.so.1")


def cuda(name, *args):
    code = getattr(driver, name)(*args)
    if code:
        raise RuntimeError(f"{name} returned CUDA error {code}")


cuda("cuInit", 0)
device = c.c_int()
cuda("cuDeviceGet", c.byref(device), 0)
context = c.c_void_p()
cuda("cuDevicePrimaryCtxRetain", c.byref(context), device)
cuda("cuCtxSetCurrent", context)
payload = bytes(range(256)) * 4096
size = c.c_size_t(len(payload))
ptr = c.c_uint64()
cuda("cuMemAlloc_v2", c.byref(ptr), size)
try:
    cuda("cuMemcpyHtoD_v2", ptr, c.c_char_p(payload), size)
    received = c.create_string_buffer(len(payload))
    cuda("cuMemcpyDtoH_v2", received, ptr, size)
    if received.raw != payload:
        raise RuntimeError("GPU round-trip mismatch")
    print("CUDA round-trip OK", len(payload), "bytes", hashlib.sha256(received.raw).hexdigest())
finally:
    cuda("cuMemFree_v2", ptr)
    cuda("cuDevicePrimaryCtxRelease_v2", device)

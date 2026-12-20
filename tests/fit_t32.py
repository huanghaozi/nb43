"""Offline host utility. Requires gguf, numpy and a compiled fit_t32 library.
Usage: python fit_t32.py lib BF16.gguf G256.gguf moments.gguf output.gguf
The output is a temporary Q4_0 container. Use pack_t32.py for deployment.
"""
import ctypes as c
from pathlib import Path
import shutil
import sys
import gguf
import numpy as np

lib, bf16, template, moments, dest = map(Path,sys.argv[1:])
if dest.exists():
    raise FileExistsError(dest)
dll = c.CDLL(str(lib.resolve()))
dll.encode.argtypes = [c.c_void_p]*3 + [c.c_int]*3
dll.encode.restype = c.c_int
src = {t.name:t for t in gguf.GGUFReader(bf16).tensors}
im = {t.name:t.data for t in gguf.GGUFReader(moments).tensors}
with template.open("rb") as inp, dest.open("xb") as out:
    shutil.copyfileobj(inp,out,1024*1024)
used = 0
for t in gguf.GGUFReader(dest,mode="r+").tensors:
    if t.tensor_type.name!="Q4_0" or not t.name.startswith("blk."):
        continue
    bf=src[t.name]
    cols,rows=map(int,bf.shape)
    if bf.tensor_type.name!="BF16" or t.data.shape!=(rows,cols//32*18):
        raise ValueError(t.name)
    m=im[t.name+".in_sum2"].flatten().astype(np.float32)
    if len(m)!=cols or not np.isfinite(m).all() or m.mean()<=0:
        raise ValueError(t.name)
    m=np.sqrt(np.maximum(m/m.mean(),0.001))
    if dll.encode(bf.data.ctypes.data,t.data.ctypes.data,m.ctypes.data,rows,cols,8):
        raise RuntimeError(t.name)
    used+=1
if used!=154:
    raise ValueError("wrong model")

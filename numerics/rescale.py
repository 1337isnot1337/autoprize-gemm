"""Evaluate the official kernels under reciprocal input rescaling on homelab."""
from pathlib import Path
import ctypes as ct
import json,subprocess,tempfile
import numpy as np
root=Path(__file__).resolve().parent.parent
manifest=json.loads((Path(__file__).with_name('entries.json')).read_text())
rng=np.random.default_rng(9136)
out={}
for ns,e in manifest.items():
    n=int(ns)
    src=root/e['source']
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/'kernel.so'
        subprocess.run(['cc','-std=gnu11','-O3','-ffast-math','-march=native','-fPIC','-shared',str(src),'-o',str(f)],check=True)
        fn=ct.CDLL(str(f)).challenge_gemm
        fn.argtypes=[ct.c_void_p]*3+[ct.c_int]*3
        out[n]={};a0=rng.uniform(-1,1,(n,n)).astype(np.float32);b0=rng.uniform(-1,1,(n,n)).astype(np.float32)
        for exp in (0,4,-4,8,-8,16,-16):
            a=np.ldexp(a0,exp);b=np.ldexp(b0,-exp);c=np.full((n,n),np.nan,np.float32)
            fn(a.ctypes.data,b.ctypes.data,c.ctypes.data,n,n,n)
            ref=a.astype(np.float64)@b.astype(np.float64)
            err=float(np.abs(c-ref).max()/max(1,np.abs(ref).max()))
            out[n][str(exp)]=err
        a=np.copy(a0);b=np.copy(b0);a[:,::2]=0;b[1::2,:]=0;c.fill(np.nan)
        fn(a.ctypes.data,b.ctypes.data,c.ctypes.data,n,n,n)
        out[n]['disjoint_absolute']=float(np.abs(c).max())
    print(n,e['entry'],*[f'{out[n][str(i)]:.2g}' for i in (0,4,8,16)],out[n]['disjoint_absolute'],flush=True)
print(json.dumps(out,indent=2))

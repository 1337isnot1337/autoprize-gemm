"""Compare FP32 kernels on fresh data and record paired local measurements."""
import argparse
import ctypes as ct
import hashlib
import json
import os
import platform
import random
import statistics
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
TIMER = """
#include <time.h>
static double elapsed(struct timespec first,struct timespec last) {
    return (last.tv_sec-first.tv_sec)+(last.tv_nsec-first.tv_nsec)*1e-9;
}
double paired_clock_calls(const float *a,const float *b,float *c,int n,int reps,double *cpu_seconds) {
    struct timespec first,last,cpu_first,cpu_last;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID,&cpu_first);
    clock_gettime(CLOCK_MONOTONIC_RAW,&first);
    for(int i=0;i<reps;++i) challenge_gemm(a,b,c,n,n,n);
    clock_gettime(CLOCK_MONOTONIC_RAW,&last);
    clock_gettime(CLOCK_THREAD_CPUTIME_ID,&cpu_last);
    *cpu_seconds=elapsed(cpu_first,cpu_last);
    return elapsed(first,last);
}
double timed_calls(const float *a,const float *b,float *c,int n,int reps) {
    double cpu_seconds;
    return paired_clock_calls(a,b,c,n,reps,&cpu_seconds);
}
"""

def fetch_public(path):
    url = 'https://autoprize.org' + path
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=15) as response:
                return json.load(response)
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)

def public_source(entry, name, size, digest=None):
    record = fetch_public(f'/api/submission?id={int(entry)}')
    if (record['id'], record['author'], record['size'], record['status']) != (entry, name, size, 'accepted'):
        raise ValueError(f'Unexpected AutoPrize record {entry}')
    code = record['code'].encode()
    if digest is not None and hashlib.sha256(code).hexdigest() != digest:
        raise ValueError(f'Public source changed for {entry}')
    return code

def compile_entry(name, source, directory, target):
    libpath = directory / (name + '.so')
    subprocess.run(['cc','-std=gnu11','-O3',f'-march={target}','-ffast-math','-fPIC','-shared',
                    '-x','c','-','-o',str(libpath)], input=source+TIMER.encode(), check=True)
    lib = ct.CDLL(str(libpath))
    lib.challenge_gemm.argtypes = [ct.c_void_p]*3 + [ct.c_int]*3
    lib.timed_calls.argtypes = [ct.c_void_p]*3 + [ct.c_int]*2
    lib.timed_calls.restype = ct.c_double
    lib.paired_clock_calls.argtypes = lib.timed_calls.argtypes + [ct.POINTER(ct.c_double)]
    lib.paired_clock_calls.restype = ct.c_double
    return lib

def buffer(shape, offset):
    sz = int(np.prod(shape))
    storage = np.empty(sz+32, dtype=np.float32)
    start = (-storage.ctypes.data//4)%16 + offset
    return storage[start:start+sz].reshape(shape)

def check(lib, size):
    rng = np.random.default_rng(1946+size)
    sample = None
    for m,n,k,off in [(size,size,size,0),(size,size,size,1),(7,5,11,1),(3,5,0,0)]:
        a,b,c = buffer((m,k),off),buffer((k,n),off),buffer((m,n),off)
        for _ in range(2):
            a[:] = rng.uniform(-1,1,a.shape)
            b[:] = rng.uniform(-1,1,b.shape)
            c.fill(np.nan)
            lib.challenge_gemm(a.ctypes.data,b.ctypes.data,c.ctypes.data,m,n,k)
            ref = a.astype(np.float64) @ b.astype(np.float64)
            error = np.max(np.abs(c-ref))/max(1.0,float(np.max(np.abs(ref))))
            if not error < 8e-5:
                raise ValueError(f'Failed at {m}x{n}x{k}, offset {off}: {error}')
        if (m,n,k,off) == (size,size,size,0):
            sample = a,b,c
    return sample

def benchmark(n, entry, rounds, directory, candidates, target, live):
    if live:
        rows = sorted(live[str(n)], key=lambda row: row['position'])
        peer = next(row for row in rows if row['author'] != '1337isnot1337')
        account = next(row for row in rows if row['author'] == '1337isnot1337')
        sources = {label:public_source(row['id'],row['author'],n) for label,row in [('peer',peer),('account',account)]}
        controls = {'peer_entry':peer['id'], 'peer_author':peer['author'], 'account_entry':account['id']}
    else:
        sources = {'account':(ROOT/entry['source']).read_bytes(), 'peer':public_source(entry['peer_entry'],entry['peer_author'],n,entry['peer_sha256'])}
        controls = {key:entry[key] for key in ('peer_entry','peer_author')}
        controls['account_entry'] = entry['entry']
    controls.update({key+'_sha256':hashlib.sha256(source).hexdigest() for key,source in sources.items()})
    older = entry['calibration']
    sources['earlier_account_entry'] = public_source(older['entry'], '1337isnot1337', n, older['sha256'])
    sources.update({p.stem:p.read_bytes() for p in candidates})
    controls['candidate_sha256'] = {p.stem:hashlib.sha256(sources[p.stem]).hexdigest() for p in candidates}
    libraries = {name:compile_entry(name,source,directory,target) for name,source in sources.items()}
    for name,lib in libraries.items():
        try:
            a,b,c = check(lib,n)
        except ValueError as exc:
            raise ValueError(f'{name}: {exc}') from exc
    args = [a.ctypes.data,b.ctypes.data,c.ctypes.data,n]
    reps = max(3, min(500000, 500000000//(2*n**3)))
    metrics = {name:[] for name in libraries}
    paired = {name:[] for name in libraries}
    order = list(libraries)
    rng = random.Random(721+n)
    for _ in range(rounds):
        rng.shuffle(order)
        speeds = {name:2*n**3*reps/libraries[name].timed_calls(*args,reps)*1e-9 for name in order}
        for name,value in speeds.items():
            metrics[name].append(value)
            paired[name].append(value/speeds['peer'])
    return ({name:{'gflops':round(statistics.median(values),3),'relative_to_peer':round(statistics.median(paired[name]),4)}
             for name,values in metrics.items()}, controls)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--sizes',nargs='+',type=int,default=[8,16,32,64,128,256,512])
    p.add_argument('--rounds',type=int,default=9)
    p.add_argument('--output',type=Path)
    p.add_argument('--target', choices=('native','znver3'),default='native',help='C compiler architecture target')
    p.add_argument('--latest-candidates', action='store_true',help='Benchmark the most recent commit that changed candidates')
    p.add_argument('--live-leaders', action='store_true',help='Fetch current leader and account sources from the live standings')
    args=p.parse_args()
    entries=json.loads((ROOT/'entries.json').read_text())
    available=sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{available[0]})
    cpu=next(l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name'))
    machine={'cpu':cpu,'compiler':subprocess.check_output(['cc','--version'],text=True).splitlines()[0],
             'target':args.target,'kernel':platform.release(),'cpu_affinity':available[0]}
    print(json.dumps(machine),flush=True)
    results={}
    controls={}
    live=fetch_public('/api/standings')['sizes'] if args.live_leaders else None
    changed=None
    if args.latest_candidates:
        batch=subprocess.check_output(['git','log','-1','--format=%H','--','candidates'],cwd=ROOT,text=True).strip()
        diff=subprocess.check_output(['git','diff-tree','--root','--no-commit-id','-r','--diff-filter=AMR','--name-only','-z',batch,'--','candidates'],cwd=ROOT)
        changed={ROOT/os.fsdecode(path) for path in diff.split(b'\0') if path}
    for n in args.sizes:
        candidates=sorted((ROOT/'candidates').glob(f'n{n}-*.c'))
        if changed is not None:
            candidates=[source for source in candidates if source in changed]
            if not candidates:
                continue
        with tempfile.TemporaryDirectory() as tmp:
            results[n],controls[n]=benchmark(n,entries[str(n)],args.rounds,Path(tmp),candidates,args.target,live)
        print(n,json.dumps(results[n]),flush=True)
    if args.output: args.output.write_text(json.dumps({'machine':machine,'controls':controls,'results':results},indent=2)+'\n')
if __name__=='__main__':main()

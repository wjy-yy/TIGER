#!/usr/bin/env python3
"""Run graph construction and query search."""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import time

def matrix(path, integer=False):
    with open(path, 'rb') as f:
        header=f.read(8)
    if len(header) != 8:
        raise ValueError(f'Bad header: {path}')
    n,d=struct.unpack('<II',header)
    if not n or not d or os.path.getsize(path)!=8+4*n*d:
        raise ValueError(f'Expected header + dense 32-bit matrix (IDs only for GT): {path}')
    if not integer and d % 4:
        raise ValueError('Vector dimension must be a multiple of 4')
    return n,d

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bin',type=Path,default=Path(__file__).resolve().parent/'build/bin')
    for name in ('base','train','train-gt','test','test-gt','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--bottom',type=Path,help='Reuse a compatible existing Bottom instead of building')
    p.add_argument('--metric',choices=['ip','cosine'],required=True,
                   help='cosine requires already unit-normalized vectors and corresponding GT')
    p.add_argument('--threads',type=int,default=32)
    p.add_argument('--query-efc',type=int,default=50)
    p.add_argument('--bottom-efc',type=int,default=500)
    p.add_argument('--ef-high',type=int,default=50)
    p.add_argument('--batch-size',type=int,default=200000)
    p.add_argument('--efs',default='100,120,150,200,300,500,800,1000,1500,2000')
    p.add_argument('--cpu',type=int,help='Pin all search work to one available CPU')
    a=p.parse_args()
    a.bin=a.bin.resolve()
    nb, d = matrix(a.base)
    nt, dt = matrix(a.train)
    nq, dq = matrix(a.test)
    ng, kg = matrix(a.train_gt, True)
    ne, ke = matrix(a.test_gt, True)
    if not(d==dt==dq and nt==ng and nq==ne and kg>=100 and ke>=100):
        raise ValueError('Dimensions/GT rows mismatch, or insufficient histories/GT columns')
    if a.threads < 1 or a.query_efc < 16 or a.ef_high < 1:
        raise ValueError('Invalid build parameters')
    # Check every GT ID against the base size.
    from array import array
    import sys
    for path in (a.train_gt,a.test_gt):
        with path.open('rb') as f:
            f.read(8)
            while True:
                b=f.read(4*262144)
                if not b:
                    break
                ids = array('I')
                ids.frombytes(b)
                if sys.byteorder != 'little':
                    ids.byteswap()
                if max(ids) >= nb:
                    raise ValueError(f'GT ID outside base: {path}')
    # Check sampled vector values and cosine normalization.
    import math
    for path in (a.base,a.train,a.test):
        n,dim=matrix(path)
        with path.open('rb') as f:
            for i in sorted({j*(n-1)//min(n-1,127) for j in range(min(n,128))} if n>1 else {0}):
                f.seek(8 + i * dim * 4)
                v = struct.unpack('<' + 'f' * dim, f.read(dim * 4))
                if not all(map(math.isfinite, v)):
                    raise ValueError(f'Nonfinite sample: {path}')
                if a.metric=='cosine' and abs(sum(x*x for x in v)-1)>0.002:
                    raise ValueError(f'Cosine requires unit vectors: {path}')
    a.out.mkdir(parents=True,exist_ok=False)
    records=[]
    def run(name,cmd):
        cmd = list(map(str, cmd))
        start = time.time()
        print(name,flush=True)
        with (a.out/(name+'.log')).open('w') as f:
            subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,
                           env={**os.environ,'OMP_NUM_THREADS':str(a.threads)})
        records.append(dict(stage=name,command=cmd,wall_seconds=time.time()-start))
        (a.out/'commands.json').write_text(json.dumps(records,indent=2))
    bottom = a.bottom or a.out / 'bottom.index'
    qi = a.out / 'query.hnsw'
    main = a.out / 'main.index'
    if not a.bottom:
        run('bottom',[a.bin/'build_bottom','--input',a.base,'--output',bottom,'--M',16,'--MEX',48,
                      '--efC',a.bottom_efc,'--threads',a.threads])
    run('repair',[a.bin/'build_index','--train_query_path',a.train,'--train_gt_path',a.train_gt,
        '--base_graph_path',bottom,'--result_index_path',main,'--metric','ip_float',
        '--k',20,'--ef_high',a.ef_high,'--gt_topk',100,'--delta_t',1073741823,'--threads',a.threads,
        '--batch_size',a.batch_size])
    run('query',[a.bin/'build_query','--input',a.train,'--output',qi,'--M',16,
                 '--efC',a.query_efc,'--threads',a.threads])
    prefix=['taskset','-c',a.cpu] if a.cpu is not None else []
    run('search',prefix+[a.bin/'search_index','--test_query_path',a.test,'--test_gt_path',a.test_gt,
        '--train_gt_path',a.train_gt,'--index_path',main,'--query_index_path',qi,
        '--result_path',a.out/'curve.csv','--per_query_result_path',a.out/'per_query.csv',
        '--K',100,'--efq',5,'--query_ef',10,'--g',100,'--seed_scale',.6,'--stagnation_ratio',.15,
        '--efs',a.efs,'--warmup_queries',min(100,nq),'--data_prefetch'])
    (a.out/'COMPLETE.json').write_text(json.dumps(dict(status='PASS',parameters={k:str(v) for k,v in vars(a).items()},
        stages=records),indent=2))
    print(a.out/'curve.csv')

if __name__ == '__main__':
    main()

"""Compile matrix-vector calls to K-tile commands, then verify the stream."""
from pathlib import Path
import numpy as np
import subprocess as sp
import tempfile,csv
root=Path(__file__).resolve().parent
rng=np.random.default_rng(42)
def rnd(shape):
    return rng.integers(-127,128,size=shape,dtype=np.int32)
def compile_case(f,L,x,w,scale):
    # Pad both row count and reduction length. Lane 0 uses low byte.
    m,k=w.shape
    cols=(-k)%16
    pad=(-m)%L
    x=np.pad(x.astype(np.int64),(0,cols))
    w=np.pad(w.astype(np.int64),((0,pad),(0,cols)))
    s=np.pad(scale.astype(np.int64),(0,pad))
    ref=w@x
    scaled=np.clip((ref*s)//65536,-32768,32767)
    for row in range(0,m,L):
        print(f'{len(x)//16:x}',file=f)
        for a,vec in zip(x,w[row:row+L].T):
            print(f'{a&255:02x}',vec[::-1].astype('uint8').tobytes().hex(),file=f)
        for j in range(row,row+L):
            print(f'{s[j]:x} {ref[j]&0xffffffff:08x} {scaled[j]&65535:04x}',file=f)
    return (m+pad)//L

data=np.load(root/'../task1/gate.npz')
# Scale each row to a signed Q8.8 output using an unsigned multiplier.
sc=np.rint(data['sx'].astype(float)*data['sw'].flatten()*2**24)
assert sc.max()<=65535 and sc.min()>=1,sc
cases=[('gate',data['x'],data['w'],sc),
       ('qk',rnd(256),rnd((64,256)),np.full(64,83)),
       ('pv',rng.integers(0,128,size=64),rnd((256,64)),np.full(256,41)),
       ('tail',rnd(37),rnd((19,37)),np.arange(1,20)*111),
       ('clip',np.full(32,127),np.tile([[127]*32,[-128]*32],(8,1)),np.full(16,65535))]
with tempfile.TemporaryDirectory() as d, (root/'cycles.csv').open('w',newline='') as out:
    writer=csv.writer(out)
    writer.writerow(['lanes','overlap','case','outputs','k','commands','cycles','checked_lanes'])
    for L in [4,8,16]:
        with open(d+'/stream.hex','w') as f:
            counts=[compile_case(f,L,x,w,s) for _,x,w,s in cases]
        for B in [0,1]:
            sp.run(['iverilog','-g2012','-Wall','-s','tb',f'-Ptb.L={L}',f'-Ptb.B={B}','-o','sim',root/'core.v',root/'tb.v'],cwd=d,check=True)
            log=sp.check_output(['vvp','sim'],cwd=d,text=True)
            cycles=[int(t.split()[1]) for t in log.splitlines() if t.startswith('OK ')]
            assert len(cycles)==sum(counts)
            for (name,x,w,s),count in zip(cases,counts):
                writer.writerow([L,B,name,len(w),len(x),count,sum(cycles[:count]),count*L])
                cycles=cycles[count:]
            print(L,B,'PASS')

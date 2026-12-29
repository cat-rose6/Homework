#!/usr/bin/env python3
"""Task 2E: signed fixed-point output requantization and dequantization.

This component experiment uses integer accumulator references from the user's
Task 2D synthetic GEMV/QK^T/PV sequences, not authentic Qwen layer tensors.
It does NOT show end-to-end network equivalence, physical power or timing.

Colab auto-upload + auto-download. Can also run locally: python script.py path.zip
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path

NAME = "Qwen35_Task2E_Quant_Dequant_Results.zip"
RTL = r'''// Task 2E: signed fixed-point output requantizer and dequantizer.
// This is an independently tested arithmetic component, not yet integrated
// into full-model Qwen inference.
// accumulator: signed integer MAC result.
// multiplier_q16: unsigned Q0.16 gain (0 .. 65535 / 65536).
// Quantize by half-away-from-zero rounding of accumulator * gain.
// Symmetric range: W4 [-7,7], W8 [-127,127] (no -8/-128 codes).
// dequant_scale_q8: unsigned fixed-point step with 8 fractional bits.
// dequantized_q8: signed Q*.8 reconstructed value, 32-bit wide.
module qwen35_requant_dequant (
  input wire signed [31:0] accumulator,
  input wire [15:0] multiplier_q16,
  input wire mode_int4,
  input wire [15:0] dequant_scale_q8,
  output reg signed [7:0] quantized,
  output wire signed [31:0] dequantized_q8,
  output reg clipped
);
  wire signed [48:0] product = $signed(accumulator) *
                                $signed({1'b0, multiplier_q16});
  wire signed [48:0] abs_product = (product < 0) ? -product : product;
  wire signed [48:0] rounded_mag = (abs_product + 49'sd32768) >>> 16;
  wire signed [48:0] scaled = (product < 0) ? -rounded_mag : rounded_mag;
  always @* begin
    clipped = 1'b0;
    if (mode_int4) begin
      if (scaled > 49'sd7) begin
        quantized = 8'sd7; clipped = 1'b1;
      end else if (scaled < -49'sd7) begin
        quantized = -8'sd7; clipped = 1'b1;
      end else begin
        quantized = scaled[7:0];
      end
    end else begin
      if (scaled > 49'sd127) begin
        quantized = 8'sd127; clipped = 1'b1;
      end else if (scaled < -49'sd127) begin
        quantized = -8'sd127; clipped = 1'b1;
      end else begin
        quantized = scaled[7:0];
      end
    end
  end
  assign dequantized_q8 = $signed(quantized) *
                          $signed({1'b0, dequant_scale_q8});
endmodule
'''
TB = r'''`timescale 1ns/1ps
module tb_qwen35_requant_dequant;
  localparam integer MAX_VECTORS=10000;
  reg signed [31:0] accumulator=0;
  reg [15:0] multiplier_q16=0;
  reg mode_int4=0;
  reg [15:0] dequant_scale_q8=0;
  wire signed [7:0] quantized;
  wire signed [31:0] dequantized_q8;
  wire clipped;
  qwen35_requant_dequant dut (.*);
  reg [31:0] amem[0:MAX_VECTORS-1];
  reg [15:0] mmem[0:MAX_VECTORS-1];
  reg [7:0] bmem[0:MAX_VECTORS-1];
  reg [15:0] smem[0:MAX_VECTORS-1];
  reg [7:0] qmem[0:MAX_VECTORS-1];
  reg [31:0] dmem[0:MAX_VECTORS-1];
  reg [7:0] cmem[0:MAX_VECTORS-1];
  reg [8*512-1:0] af,mf,bf,sf,qf,df,cf;
  integer cnt=0, i, clip_count=0, m4count=0, m8count=0;
  initial begin
    if(!$value$plusargs("COUNT=%d",cnt)||
       !$value$plusargs("A_FILE=%s",af)||
       !$value$plusargs("M_FILE=%s",mf)||
       !$value$plusargs("B_FILE=%s",bf)||
       !$value$plusargs("S_FILE=%s",sf)||
       !$value$plusargs("Q_FILE=%s",qf)||
       !$value$plusargs("D_FILE=%s",df)||
       !$value$plusargs("C_FILE=%s",cf)) $fatal(1,"Missing arguments");
    if(cnt<1 || cnt>MAX_VECTORS) $fatal(1,"Invalid test count");
    $readmemh(af,amem,0,cnt-1);
    $readmemh(mf,mmem,0,cnt-1);
    $readmemh(bf,bmem,0,cnt-1);
    $readmemh(sf,smem,0,cnt-1);
    $readmemh(qf,qmem,0,cnt-1);
    $readmemh(df,dmem,0,cnt-1);
    $readmemh(cf,cmem,0,cnt-1);
    for (i=0;i<cnt;i=i+1) begin
      accumulator=amem[i];
      multiplier_q16=mmem[i];
      mode_int4=bmem[i][0];
      dequant_scale_q8=smem[i];
      #1;
      if (quantized !== $signed(qmem[i]))
        $fatal(1,"Quant mismatch i=%0d acc=%0d mul=%0d int4=%0d got=%0d expected=%0d",
           i,accumulator,multiplier_q16,mode_int4,quantized,$signed(qmem[i]));
      if (dequantized_q8 !== $signed(dmem[i]))
        $fatal(1,"Dequant mismatch i=%0d got=%0d expected=%0d",
          i,dequantized_q8,$signed(dmem[i]));
      if (clipped !== cmem[i][0])
        $fatal(1,"Clipped mismatch i=%0d",i);
      if (clipped) clip_count=clip_count+1;
      if (mode_int4) m4count=m4count+1;
      else m8count=m8count+1;
    end
    $display("PASS TASK2E vectors=%0d mode4=%0d mode8=%0d clipped=%0d",
      cnt,m4count,m8count,clip_count);
    $finish;
  end
endmodule
'''

def to_s32(hexword):
    n=int(hexword,16)
    if n > 0xffffffff: raise ValueError(f'not a 32 bit hex: {hexword}')
    return n-0x100000000 if n >= 0x80000000 else n

def quant_ref(acc:int,mult:int,mode:int,scale:int):
    assert -(1<<31)<=acc<(1<<31) and 0<=mult<=65535 and 0<=scale<=65535
    v=abs(acc)*mult
    mag=(v+32768)//65536
    scaled=-mag if acc<0 else mag
    limit=7 if mode else 127
    clip=(scaled > limit) or (scaled < -limit)
    q=max(-limit,min(limit,scaled))
    dq=q*scale  # output is signed fixed point with 8 fractional bits
    assert -(1<<31)<=dq<(1<<31)
    return q,dq,int(clip)

def hex_lines(data):
    return [s.strip() for s in data.decode().splitlines() if s.strip()]

def make_vectors(z):
    rows=list(csv.DictReader(io.StringIO(z.read('simulation_summary.csv').decode())))
    if len(rows)!=16 or any(r['status']!='RTL_PASS' for r in rows):
        raise ValueError('Task 2D ZIP does not contain 16 passing integration cases')
    status=json.loads(z.read('status.json'))
    if 'PASS_16_SEQUENCES_48_JOBS' not in status.get('status',''):
        raise ValueError('Invalid Task 2D status')
    for row in rows:
        log=z.read('simulation_logs/'+row['case']+'.log').decode()
        if 'exit_code: 0' not in log or 'PASS INTEGRATION' not in log or log.count('PASS JOB')!=3:
            raise ValueError('Invalid Task 2D simulation: '+row['case'])
    test=[]
    counts=Counter()
    for row in rows:
        name=row['case']
        expected=int(row['verified_outputs'])
        outputs=[]
        for stem in ('G','QG','VG'):
            outputs += [(stem,to_s32(x)) for x in hex_lines(z.read(f'vectors/{name}/{stem}.hex'))]
        if len(outputs)!=expected: raise ValueError(f'Unexpected outputs: {name}')
        for idx,(op,acc) in enumerate(outputs):
            for mode in (0,1):
                # Include adaptive gains as well as tiny gains and clipping stress cases.
                mult_candidates=[1, 17, 257, 4096, 32768, 65535]
                if idx % 3 == 0:
                    target=4 if mode else 48
                    mult=max(1,min(65535,round(65536*target/max(1,abs(acc)))))
                else:
                    mult=mult_candidates[(idx+mode)%len(mult_candidates)]
                scale=[0,1,128,256,512,1024,32768,65535][(idx+mode)%8]
                q,dq,clipped=quant_ref(acc,mult,mode,scale)
                test.append((acc,mult,mode,scale,q,dq,clipped,name,op))
                counts[(op,mode)]+=1
    # Purposeful extremes, signed rounding boundaries and saturation.
    extremes=[-(1<<31),-(1<<30),-65537,-65536,-65535,-32769,-32768,-256,
              -128,-127,-8,-7,-1,0,1,7,8,127,128,256,32767,32768,
              65535,65536,65537,(1<<30),(1<<31)-1]
    for mode in (0,1):
        for acc in extremes:
            for mult in (0,1,32768,65535):
                scale=256 if acc%2==0 else 65535
                q,dq,clipped=quant_ref(acc,mult,mode,scale)
                test.append((acc,mult,mode,scale,q,dq,clipped,'boundary','edge'))
    return test,counts,rows

def write_vectors(test, root):
    root.mkdir(exist_ok=True,parents=True)
    names=[('A','accumulator',8,lambda x:x & 0xffffffff),
           ('M','multiplier',4,lambda x:x),('B','mode',2,lambda x:x),
           ('S','dequant_scale',4,lambda x:x),('Q','quantized',2,lambda x:x & 255),
           ('D','dequantized',8,lambda x:x & 0xffffffff),('C','clipped',2,lambda x:x)]
    for letter,_,width,_ in names:
        idx={'A':0,'M':1,'B':2,'S':3,'Q':4,'D':5,'C':6}[letter]
        valfn=next(fn for l,n,w,fn in names if l==letter)
        (root/(letter+'.hex')).write_text(''.join(f'{valfn(t[idx]):0{width}x}\n' for t in test))
    with (root/'reference.csv').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['accumulator','multiplier_q16','mode_int4','dequant_scale_q8','quantized','dequantized_q8','clipped','source_case','source_operation'])
        wr.writerows(test)

def call(cmd, path, outfile, timeout=600):
    p=subprocess.run(cmd,cwd=path,capture_output=True,text=True,timeout=timeout)
    Path(outfile).write_text('command: '+' '.join(str(x) for x in cmd)+'\nexit_code: '+str(p.returncode)+'\n'+p.stdout+'\n'+p.stderr)
    if p.returncode!=0: raise RuntimeError(f'{cmd[0]} returned {p.returncode}; see {outfile}')
    return p.stdout+p.stderr

def ensure_tools():
    if shutil.which('iverilog') and shutil.which('yosys'):return
    if shutil.which('apt-get') is None or os.geteuid()!=0:
        raise RuntimeError('Icarus Verilog and Yosys are required. Run in Google Colab CPU runtime.')
    print('Installing Icarus Verilog and Yosys in Colab...',flush=True)
    subprocess.run(['apt-get','update','-qq'],check=True,timeout=180)
    subprocess.run(['apt-get','install','-qq','-y','iverilog','yosys'],check=True,timeout=240)

def get_input():
    if len(sys.argv)>1 and Path(sys.argv[1]).is_file(): return Path(sys.argv[1])
    try:
        from google.colab import files
        print('Upload Qwen35_Task2D_Unified_Integration_Results.zip',flush=True)
        uploaded=files.upload()
        vals=[x for x in uploaded if x.lower().endswith('.zip')]
        if len(vals)!=1:raise RuntimeError('Upload exactly one Task 2D ZIP')
        return Path(vals[0]).resolve()
    except ImportError:
        raise RuntimeError('Supply Task 2D ZIP as command line argument outside Colab')

def zip_folder(out, outpath):
    with zipfile.ZipFile(outpath,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob('*'):
            if f.is_file(): z.write(f,f.relative_to(out))

def main():
    src=get_input()
    out=Path('/content/Qwen35_Task2E_Quant_Dequant_Results') if Path('/content').is_dir() else Path('Qwen35_Task2E_Quant_Dequant_Results')
    out.mkdir(parents=True,exist_ok=True)
    summary={'stage':'Task 2E','source_archive':src.name,'status':'STARTED'}
    try:
        with zipfile.ZipFile(src) as z:
            test,counts,source_rows=make_vectors(z)
        print('Verified Task 2D archive, generating',len(test),'quant/dequant reference vectors',flush=True)
        write_vectors(test,out/'vectors')
        (out/'qwen35_requant_dequant.v').write_text(RTL)
        (out/'tb_qwen35_requant_dequant.sv').write_text(TB)
        ensure_tools()
        print('Running Icarus Verilog...',flush=True)
        call(['iverilog','-g2012','-s','tb_qwen35_requant_dequant','-o','quant_tb.vvp',
              'qwen35_requant_dequant.v','tb_qwen35_requant_dequant.sv'],out,out/'compile.log')
        vec=out/'vectors'
        args=['vvp','quant_tb.vvp',f'+COUNT={len(test)}'] + [f'+{s}_FILE={vec/(s+".hex")}' for s in ('A','M','B','S','Q','D','C')]
        log=call(args,out,out/'simulation.log')
        match=re.search(r'PASS TASK2E vectors=(\d+) mode4=(\d+) mode8=(\d+) clipped=(\d+)',log)
        if not match or int(match.group(1))!=len(test):raise RuntimeError('RTL pass signature missing/wrong')
        print(match.group(0),flush=True)
        print('Running generic Yosys synthesis...',flush=True)
        yosys_command='read_verilog qwen35_requant_dequant.v; synth -top qwen35_requant_dequant; check -assert; stat'
        ys=call(['yosys','-p',yosys_command],out,out/'yosys_quant_dequant.log',timeout=300)
        if 'End of script' not in ys:raise RuntimeError('Yosys completion not confirmed')
        summary.update({'status':'PASS','reference_vectors':len(test),
            'source_cases':len(source_rows),'int4_vectors':int(match.group(2)),
            'int8_vectors':int(match.group(3)),'clipped_vectors':int(match.group(4)),
            'rtl_simulation':'PASS','generic_yosys_synthesis':'PASS',
            'scope':'fixed-point quant/dequant component applied to synthetic Task 2D MAC outputs',
            'limits':['Not real Qwen activations or learned scales',
                      'Not directly integrated into Task 2D controller',
                      'Not a full Qwen inference engine',
                      'No power, physical area or rated frequency']})
    except Exception as exc:
        summary.update({'status':'ERROR','error':repr(exc)})
        (out/'ERROR.txt').write_text(repr(exc))
        print('ERROR:',repr(exc),flush=True)
    (out/'status.json').write_text(json.dumps(summary,indent=2))
    (out/'README.txt').write_text('Task 2E: fixed-point output quantization/dequantization.\n'
       'Uses Task 2D synthetic reference accumulators. No end-to-end Qwen evaluation.\n'
       'Q0.16 multiplier, half-away-from-zero rounding, symmetric W4/W8 saturation,\n'
       'then dequantization using a Q8.8 scale. This is a hardware-interface pilot.\n')
    archive=out.parent/NAME
    zip_folder(out,archive)
    print('Results ZIP:',archive,'status:',summary['status'],flush=True)
    try:
        from google.colab import files
        files.download(str(archive))
    except ImportError: pass
    if summary['status']!='PASS':raise RuntimeError('Task 2E failed: see ERROR.txt in result ZIP')
if __name__=='__main__':main()

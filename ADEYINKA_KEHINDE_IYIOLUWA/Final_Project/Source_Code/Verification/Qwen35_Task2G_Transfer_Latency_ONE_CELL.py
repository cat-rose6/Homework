#!/usr/bin/env python3
"""Task 2G: transfer-inclusive RTL latency audit of the verified Task 2F accelerator.

Colab CPU runner. Loads the successful Task 2F results ZIP, reuses exact RTL and test
vectors, instruments the *testbench only*, and compares 1 versus 4 MAC lanes including
input buffer loading and command handshake cycles. Does not estimate physical PPA.
"""
from __future__ import annotations
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import traceback
import zipfile
from pathlib import Path

NAME = "Qwen35_Task2G_Transfer_Latency_Results.zip"
BASE = Path('/content') if Path('/content').is_dir() else Path.cwd()
WORK = BASE / 'Qwen35_Task2G_Transfer_Work'
OUTPUT = BASE / 'Qwen35_Task2G_Transfer_Results'

RTL_FILES = [
    'qwen35_gemv.v', 'qwen35_attention_matmul.v', 'qwen35_unified_top.v',
    'qwen35_requant_dequant.v', 'qwen35_unified_top_quant.v'
]
VECTOR_MAP = {
    'A_FILE':'A', 'W_FILE':'W', 'G_FILE':'G', 'Q_FILE':'Q',
    'K_FILE':'K', 'P_FILE':'P', 'V_FILE':'V', 'QG_FILE':'QG',
    'VG_FILE':'VG', 'QUANT_FILE':'QE', 'DEQUANT_FILE':'DE', 'CLIP_FILE':'CE'
}
CASE_RX = re.compile(r'^K(?P<K>\d+)_N(?P<N>\d+)_D(?P<D>\d+)_(?P<stress>normal|extreme)_W(?P<W>4|8)_lanes(?P<lanes>1|4)$')


def run(cmd, cwd=WORK, timeout=180):
    p = subprocess.run(cmd, cwd=str(cwd), stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, timeout=timeout)
    if p.returncode:
        raise RuntimeError(f"Command failed (exit={p.returncode}): {' '.join(map(str,cmd))}\n{p.stdout[-5000:]}")
    return p.stdout


def instrument_testbench(src):
    """Change no RTL: add clock counters and log each input load / compute job."""
    edits = [
      ('reg clk=0; always #5 clk=~clk;',
       'reg clk=0; always #5 clk=~clk;\n'
       'integer cycle_counter=0;\n'
       'always @(posedge clk) cycle_counter=cycle_counter+1;\n'
       'integer load_begin, load_end;'),
      ('    input integer macs;\n    begin',
       '    input integer macs;\n    integer job_begin;\n    begin\n        job_begin=cycle_counter;'),
      ('        $display("PASS JOB op=%0d lanes=%0d cycles=%0d macs=%0d",op,PE_COUNT,active_cycles,mac_count);',
       '        $display("PASS JOB op=%0d lanes=%0d cycles=%0d macs=%0d",op,PE_COUNT,active_cycles,mac_count);\n'
       '        $display("TIMING_JOB op=%0d lanes=%0d elapsed_cycles=%0d active_cycles=%0d",'
       'op,PE_COUNT,cycle_counter-job_begin,active_cycles);'),
      ('    repeat(4) @(negedge clk);rst_n=1;',
       '    repeat(4) @(negedge clk);rst_n=1; load_begin=cycle_counter;'),
      ('    k_length=K;weight_is_int4=MODE4;seq_len=N;head_dim=D;',
       '    load_end=cycle_counter;\n'
       '    $display("TIMING_LOAD lanes=%0d load_cycles=%0d payload_cycles=%0d",'
       'PE_COUNT, load_end-load_begin, N_INPUTS*K + nw + N*D + N*N);\n'
       '    k_length=K;weight_is_int4=MODE4;seq_len=N;head_dim=D;'),
    ]
    for old, new in edits:
        occurrences = src.count(old)
        if occurrences != 1:
            raise AssertionError(f'Instrumentation anchor mismatch ({occurrences}): {old[:90]}')
        src = src.replace(old, new, 1)
    return src


def ensure_iverilog():
    if shutil.which('iverilog') and shutil.which('vvp'):
        return
    if not shutil.which('apt-get'):
        raise RuntimeError('Icarus Verilog missing. Run in Google Colab CPU runtime.')
    print('Installing Icarus Verilog in Colab...', flush=True)
    run(['apt-get', 'update', '-qq'], cwd=BASE, timeout=210)
    run(['apt-get', 'install', '-y', '-qq', 'iverilog'], cwd=BASE, timeout=210)
    if not (shutil.which('iverilog') and shutil.which('vvp')):
        raise RuntimeError('Icarus Verilog did not install')


def check_archive(archive):
    s = json.loads(archive.read('status.json'))
    if s.get('status') != 'PASS':
        raise RuntimeError('Task 2F ZIP is not PASS. Use the corrected successful ZIP.')
    for item in ('rtl_simulation','yosys_lane1','yosys_lane4'):
        x = s['checks'].get(item)
        if isinstance(x,dict): x=x.get('status')
        if x != 'PASS': raise RuntimeError('Task 2F prior evidence failed: ' + item)
    summary = list(csv.DictReader(io.StringIO(archive.read('simulation_summary.csv').decode())))
    if len(summary) != 16 or any(row['status'] != 'PASS' for row in summary):
        raise RuntimeError('Missing prior RTL simulation cases')
    return s, summary


def make_case_command(row):
    name=row['case']; match=CASE_RX.fullmatch(name)
    if not match: raise ValueError('Unexpected case name: '+name)
    p={key:int(value) if value.isdigit() else value for key,value in match.groupdict().items()}
    qlen = 2*8 + p['N']**2 + p['N']*p['D']
    cmd = ['vvp', f"task2g_lane{p['lanes']}.vvp",f"+L={p['K']}",
           f"+N={p['N']}", f"+D={p['D']}", f"+MODE4={int(p['W']==4)}", f"+QLEN={qlen}"]
    for k,suffix in VECTOR_MAP.items():
        cmd.append(f'+{k}=vectors/{name}/{suffix}.hex')
    return cmd,p


def parse_sim(out, p, expected_outputs):
    assert 'PASS QUANT INTEGRATION' in out, 'No integration PASS marker'
    loads=re.findall(r'TIMING_LOAD lanes=(\d+) load_cycles=(\d+) payload_cycles=(\d+)',out)
    jobs=re.findall(r'TIMING_JOB op=(\d+) lanes=(\d+) elapsed_cycles=(\d+) active_cycles=(\d+)',out)
    if len(loads)!=1 or len(jobs)!=3:
        raise AssertionError('Missing hardware timing markers')
    ld_lane, load, payload = map(int,loads[0]);load=int(load);payload=int(payload)
    if ld_lane!=p['lanes']:raise AssertionError('Lane mismatch in load timing')
    predicted = 2*p['K'] + 8*p['K']//(2 if p['W']==4 else 1) + p['N']*p['D'] + p['N']*p['N']
    if payload!=predicted: raise AssertionError(f'Transfer count mismatch {payload} vs {predicted}')
    if load < payload: raise AssertionError('Observed load cycles less than submitted writes')
    job_elapsed,active = [],[]
    for expected_op, (op,lane,elapsed,act) in enumerate(jobs):
        op,lane,elapsed,act=map(int,(op,lane,elapsed,act))
        if lane!=p['lanes'] or op!=expected_op: raise AssertionError('Job ordering incorrect')
        if elapsed < act:raise AssertionError('Elapsed cycles less than active cycles')
        job_elapsed.append(elapsed);active.append(act)
    done=re.search(r'PASS QUANT INTEGRATION K=(\d+) N=(\d+) D=(\d+) W(\d+) lanes=(\d+) outputs=(\d+)',out)
    if not done or int(done.group(6))!=expected_outputs:
        raise AssertionError('Incorrect output count')
    return {
      'case': f"K{p['K']}_N{p['N']}_D{p['D']}_{p['stress']}_W{p['W']}_lanes{p['lanes']}",
      'lanes':p['lanes'],'weight_bits':p['W'],'K':p['K'],'N':p['N'],'D':p['D'],'stress':p['stress'],
      'outputs':int(done.group(6)),'input_payload_cycles':payload,'input_loading_cycles':load,
      'gemv_elapsed_cycles':job_elapsed[0],'qkt_elapsed_cycles':job_elapsed[1],
      'pv_elapsed_cycles':job_elapsed[2], 'active_compute_cycles':sum(active),
      'command_compute_cycles':sum(job_elapsed),
      'input_plus_compute_cycles':load+sum(job_elapsed),
      'macs':2*8*p['K']+2*p['N']*p['N']*p['D'],
      'ops_per_cycle':(2*(2*8*p['K']+2*p['N']*p['N']*p['D']))/(load+sum(job_elapsed)),
      'status':'PASS'
    }


def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    from google.colab import files
    print('Task 2G — INPUT TRANSFER + COMPUTE LATENCY')
    print('Upload the corrected PASS Qwen35_Task2F_Integrated_Quant_Results (1).zip')
    incoming=files.upload();zips=[n for n in incoming if n.lower().endswith('.zip')]
    if len(zips)!=1: raise RuntimeError('Upload exactly one corrected Task 2F results ZIP')
    input_path=Path(zips[0]).resolve()
    if WORK.exists():shutil.rmtree(WORK)
    if OUTPUT.exists():shutil.rmtree(OUTPUT)
    WORK.mkdir(parents=True);OUTPUT.mkdir(parents=True)
    result_status={'task':'2G','status':'INCOMPLETE','source_zip_sha256':hashlib.sha256(input_path.read_bytes()).hexdigest()}
    try:
        with zipfile.ZipFile(input_path) as z:
            previous_status, cases=check_archive(z)
            # Extract only verified required source and vectors, never arbitrary archive paths.
            for name in RTL_FILES:
                (WORK/name).write_bytes(z.read(name))
            bench=instrument_testbench(z.read('tb_qwen35_unified_quant.sv').decode())
            (WORK/'tb_task2g_timed.sv').write_text(bench,encoding='utf-8')
            for row in cases:
                case=row['case'];assert CASE_RX.fullmatch(case), 'Unexpected case path';dest=WORK/'vectors'/case;dest.mkdir(parents=True,exist_ok=True)
                for suffix in VECTOR_MAP.values():
                    (dest/f'{suffix}.hex').write_bytes(z.read(f'vectors/{case}/{suffix}.hex'))
        ensure_iverilog()
        for lanes in (1,4):
            c=['iverilog','-g2012','-s','tb_qwen35_unified_quant',
               f'-Ptb_qwen35_unified_quant.PE_COUNT={lanes}',
               '-o',f'task2g_lane{lanes}.vvp']+RTL_FILES+['tb_task2g_timed.sv']
            log=run(c,timeout=120)
            (OUTPUT/f'compile_lane{lanes}.log').write_text(' '.join(c)+'\n'+log)
        results=[]
        (OUTPUT/'simulation_logs').mkdir(exist_ok=True)
        for row in cases:
            cmd,p=make_case_command(row)
            log=run(cmd,timeout=180)
            (OUTPUT/'simulation_logs'/f"{row['case']}.log").write_text(log)
            results.append(parse_sim(log,p,int(row['outputs'])))
            print('PASS',row['case'], 'input+compute cycles',results[-1]['input_plus_compute_cycles'],flush=True)
        results.sort(key=lambda r:r['case'])
        write_csv(OUTPUT/'transfer_inclusive_cases.csv',results)
        pairing={}
        for r in results:
            key=r['case'].rsplit('_lanes',1)[0]
            pairing.setdefault(key,{})[r['lanes']]=r
        comparison=[]
        for key,pair in sorted(pairing.items()):
            if set(pair)!={1,4}:raise AssertionError('Unpaired lanes for '+key)
            one,four=pair[1],pair[4]
            if one['input_loading_cycles']!=four['input_loading_cycles']:
                raise AssertionError('Loading cycles differ by lane for same testcase')
            if one['macs']!=four['macs']:raise AssertionError('MAC work mismatch')
            comparison.append({
                'workload':key,'load_cycles':one['input_loading_cycles'],
                'compute_cycles_1lane':one['active_compute_cycles'],
                'compute_cycles_4lane':four['active_compute_cycles'],
                'input_plus_compute_1lane':one['input_plus_compute_cycles'],
                'input_plus_compute_4lane':four['input_plus_compute_cycles'],
                'input_inclusive_speedup':round(one['input_plus_compute_cycles']/four['input_plus_compute_cycles'],6),
                'lane1_ops_per_cycle':round(one['ops_per_cycle'],6),
                'lane4_ops_per_cycle':round(four['ops_per_cycle'],6),
                'weight_bits':one['weight_bits'], 'macs':one['macs'],
            })
        write_csv(OUTPUT/'paired_lane_comparison.csv',comparison)
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            labs=[r['workload'].replace('K16_N8_D16_','large_').replace('K8_N4_D8_','small_') for r in comparison]
            fig,ax=plt.subplots(figsize=(13,5))
            xx=list(range(len(comparison)))
            ax.plot(xx,[r['input_plus_compute_1lane'] for r in comparison],marker='o',label='1 lane')
            ax.plot(xx,[r['input_plus_compute_4lane'] for r in comparison],marker='s',label='4 lanes')
            ax.set_xticks(xx,labs,rotation=35,ha='right')
            ax.set_ylabel('Input loading + command + computation cycles')
            ax.set_title('Task 2G — Transfer-inclusive latency (excluding output transfers)')
            ax.legend();ax.grid(alpha=0.25)
            fig.tight_layout();fig.savefig(OUTPUT/'transfer_inclusive_cycles.png',dpi=180);plt.close(fig)
        except Exception as e:
            (OUTPUT/'plot_warning.txt').write_text(str(e))
        result_status.update(status='PASS',simulation_cases=len(results),paired_comparisons=len(comparison),
                             prior_cells_lane1=previous_status['checks'].get('generic_cells_lane1'),
                             prior_cells_lane4=previous_status['checks'].get('generic_cells_lane4'))
        (OUTPUT/'README_LIMITATIONS.txt').write_text('''TASK 2G — Input transfer plus compute latency; incremental validation of the Task 2F RTL.\n\nAll 16 original Task 2F output verification test cases are rerun unchanged in functionality.\nThe testbench was instrumented with cycle counters; RTL modules were not changed.\nInput loading includes writes into activation, weight, Q/K/V and P buffers.\nQ, K and V are written in parallel over three independent ports, which is an optimistic interface assumption.\nThe comparison adds per-job launch/handshake overhead and measured active computation cycles.\nOutput readback/transfer is NOT counted: reads are testbench combinational peeks, not a bus protocol.\nThe experiment is not a full memory-hierarchy/DRAM model, not end-to-end language-model inference.\nNo actual clock frequency, power, timing closure, TOPS/W, or physical area are established.\nPrior Yosys cell values are only reduced-buffer generic cell counts.\nThe input Task 2F archive may contain a stale ERROR.txt: only status.json and fresh tool logs are used.\n''')
    except Exception:
        result_status['status']='FAIL'
        (OUTPUT/'ERROR.txt').write_text(traceback.format_exc())
        print('ERROR:',traceback.format_exc(),flush=True)
    finally:
        (OUTPUT/'status.json').write_text(json.dumps(result_status,indent=2))
        zip_path=BASE/NAME
        with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for f in OUTPUT.rglob('*'):
                if f.is_file():z.write(f,arcname=f.relative_to(OUTPUT))
        print('Results ZIP:',zip_path,'bytes:',zip_path.stat().st_size,flush=True)
        files.download(str(zip_path))
        if result_status['status']!='PASS':
            raise RuntimeError('Task 2G failed; inspect ERROR.txt inside ZIP')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Task 3A: reproducible generic Yosys baseline using verified Task 2J RTL.

This does NOT measure physical ASIC area, timing, power, or TOPS/W.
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
import sys
import tempfile
import traceback
import zipfile
from collections import Counter
from pathlib import Path

NAME = "Qwen35_Task3A_Yosys_Baseline_Results.zip"
SOURCE_NAMES = [
    "qwen35_gemv.v", "qwen35_attention_matmul.v", "qwen35_unified_top.v",
    "qwen35_requant_dequant.v", "qwen35_unified_top_quant.v",
    "qwen35_shared_io_top.v",
]
ROOT = Path.cwd() / "Qwen35_Task3A_Work"
ROOT.mkdir(exist_ok=True)

PORTS = """
    input wire clk, rst_n,
    input wire cmd_valid,
    input wire [1:0] cmd_op,
    input wire [11:0] k_length,
    input wire weight_is_int4,
    input wire [7:0] seq_len, head_dim,
    input wire [15:0] requant_multiplier_q16, dequant_scale_q8,
    input wire bus_valid, bus_write,
    input wire [3:0] bus_target,
    input wire [15:0] bus_addr,
    input wire [7:0] bus_wdata,
    output wire bus_ready,
    output wire bus_error, bus_rvalid,
    output wire [31:0] bus_rdata,
    output wire busy, done, cmd_error,
    output wire [1:0] last_op,
    output wire [31:0] active_cycles, mac_count,
    output wire [31:0] accepted_writes, accepted_reads
"""
PORT_NAMES = [
    "clk", "rst_n", "cmd_valid", "cmd_op", "k_length",
    "weight_is_int4", "seq_len", "head_dim", "requant_multiplier_q16",
    "dequant_scale_q8", "bus_valid", "bus_write", "bus_target", "bus_addr",
    "bus_wdata", "bus_ready", "bus_error", "bus_rvalid", "bus_rdata",
    "busy", "done", "cmd_error", "last_op", "active_cycles",
    "mac_count", "accepted_writes", "accepted_reads",
]


def emit_wrapper(lanes: int) -> str:
    top = f"task3a_lane{lanes}_top"
    conns = ",\n        ".join(f".{x}({x})" for x in PORT_NAMES)
    return f"""// Task 3A: fixed and identical reduced-buffer workload dimensions.
// This wrapper is NOT a full Qwen3.5 inference accelerator.
module {top} ({PORTS});
    qwen35_shared_io_top #(
        .K_MAX(8), .N_OUT(8), .N_INPUTS(2),
        .MAX_SEQ(4), .MAX_DIM(8), .LANES({lanes})
    ) core (
        {conns}
    );
endmodule
"""


def pick_zip() -> Path:
    candidates = sorted(Path.cwd().glob("*Task2J*Results*.zip"))
    if candidates:
        print("Using existing archive:", candidates[-1], flush=True)
        return candidates[-1]
    try:
        from google.colab import files
        print("Upload Qwen35_Task2J_Readback_Policy_Results.zip", flush=True)
        uploaded = files.upload()
        candidates = [Path(name) for name in uploaded if name.lower().endswith(".zip")]
    except ImportError:
        candidates = []
    if len(candidates) != 1:
        raise ValueError("Please provide exactly one Task 2J results ZIP.")
    return candidates[0]


def validate_archive(path: Path, work: Path) -> list[dict]:
    with zipfile.ZipFile(path, 'r') as z:
        names = set(z.namelist())
        if not set(SOURCE_NAMES).issubset(names):
            raise ValueError("Task 2J ZIP is missing required RTL sources")
        status = json.loads(z.read('status.json'))
        if status.get('status') != 'PASS' or status.get('simulation_cases') != 48:
            raise ValueError("Task 2J status is not PASS with 48 cases")
        digests = json.loads(z.read('source_sha256.json'))
        for name in SOURCE_NAMES:
            content = z.read(name)
            if hashlib.sha256(content).hexdigest() != digests.get(name):
                raise ValueError(f"Source SHA256 mismatch: {name}")
            (work / name).write_bytes(content)
        cases = list(csv.DictReader(io.StringIO(z.read('readback_cases.csv').decode())))
        if len(cases) != 48 or any(r['status'] != 'PASS' for r in cases):
            raise ValueError('Task 2J readback CSV failed verification')
        logs = [x for x in names if x.startswith('simulation_logs/') and x.endswith('.log')]
        if len(logs) != 48 or any('PASS READBACK POLICY' not in z.read(x).decode() for x in logs):
            raise ValueError('Task 2J simulation logs incomplete')
        print('Task 2J archive verified: 48/48 simulations PASS; RTL hashes match.', flush=True)
        return cases


def ensure_yosys() -> str:
    y = shutil.which('yosys')
    if y:
        return y
    if not shutil.which('apt-get'):
        raise RuntimeError('Yosys not found and apt-get unavailable. Use Google Colab.')
    print('Installing Yosys using apt-get (Colab CPU runtime is sufficient)...', flush=True)
    for cmd in [['apt-get', '-qq', 'update'], ['apt-get', '-qq', 'install', '-y', 'yosys']]:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, timeout=240, check=False)
        if p.returncode:
            raise RuntimeError(f"Installation failed: {' '.join(cmd)}\n{p.stdout[-2500:]}")
    y = shutil.which('yosys')
    if not y:
        raise RuntimeError('Yosys executable not found after install')
    return y


def generic_synth(yosys: str, work: Path, lanes: int) -> dict:
    top = f'task3a_lane{lanes}_top'
    wrapper = f'{top}.v'
    (work / wrapper).write_text(emit_wrapper(lanes))
    json_file = f'{top}_netlist.json'
    script = '; '.join([
        'read_verilog -sv ' + ' '.join(SOURCE_NAMES + [wrapper]),
        f'hierarchy -check -top {top}',
        f'synth -flatten -top {top}',
        'check -assert',
        'stat',
        'ltp -noff',
        f'write_json {json_file}',
    ])
    cmd = [yosys, '-Q', '-T', '-p', script]
    print('Running generic synthesis:', top, flush=True)
    try:
        p = subprocess.run(cmd, cwd=work, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, timeout=900)
    except subprocess.TimeoutExpired as e:
        (work / f'{top}.log').write_text((e.stdout or b'').decode(errors='replace') if isinstance(e.stdout, bytes) else (e.stdout or ''))
        raise RuntimeError(f'Yosys synthesis timed out: {top}')
    (work / f'{top}.log').write_text(p.stdout)
    if p.returncode:
        raise RuntimeError(f'Yosys failed for {top}:\n{p.stdout[-3800:]}')
    net = json.loads((work / json_file).read_text())
    if top not in net.get('modules', {}):
        raise RuntimeError('Synthesized top missing from JSON')
    cells = net['modules'][top].get('cells', {})
    c = Counter(x['type'] for x in cells.values())
    ff = sum(v for k, v in c.items() if k.startswith('$_DFF') or k.startswith('$_SDFF'))
    depth = re.findall(r'length of longest topological path:\s*(\d+)', p.stdout, flags=re.I)
    ltp = int(depth[-1]) if depth else None
    if not ('Found and reported 0 problems' in p.stdout or '0 problems' in p.stdout):
        # `check -assert` returning successfully already guarantees it did not fail.
        pass
    result = {
        'design': top, 'lanes': lanes, 'K_MAX': 8, 'N_OUT': 8,
        'N_INPUTS': 2, 'MAX_SEQ': 4, 'MAX_DIM': 8,
        'yosys_generic_cells': len(cells),
        'generic_flop_cells': ff,
        'topological_path_logic_nodes': ltp,
        'primitive_counts': dict(sorted(c.items())),
        'yosys_check': 'PASS',
        'mapping_level': 'Yosys generic primitives, not technology-mapped area',
    }
    # Retain human-readable detail; avoid a large netlist in user ZIP.
    (work / f'{top}_metrics.json').write_text(json.dumps(result, indent=2))
    (work / json_file).unlink(missing_ok=True)
    return result


def write_readback_data(work: Path, cases: list[dict]) -> None:
    columns = ['workload', 'lanes', 'weight_bits', 'outputs', 'read_policy',
               'total_cycles', 'assumed_clock_MHz', 'illustrative_latency_us',
               'illustrative_OPS_per_s', 'clock_is_measured']
    out = []
    for r in cases:
        for mhz in (25, 50, 100):
            # Count one multiplication + one addition as two elementary operations.
            k, n, d = int(r['K']), int(r['N']), int(r['D'])
            # GEMV has two activation vectors, eight output rows in this test.
            macs = 2*8*k + n*n*d + n*d*n
            cycles = int(r['total_cycles'])
            out.append({
                'workload': r['case'], 'lanes': r['lanes'], 'weight_bits': r['weight_bits'],
                'outputs': r['outputs'], 'read_policy': r['read_policy'],
                'total_cycles': cycles, 'assumed_clock_MHz': mhz,
                'illustrative_latency_us': round(cycles / mhz, 6),
                'illustrative_OPS_per_s': round((2*macs*mhz*1e6)/cycles, 3),
                'clock_is_measured': 'NO — illustrative assumption only',
            })
    with (work / 'assumed_clock_scenarios_NOT_MEASURED.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader(); w.writerows(out)


def create_zip(work: Path, output: Path, ok: bool) -> None:
    keep = ['README_SCOPE.txt', 'status.json', 'Task3A_summary.csv',
            'assumed_clock_scenarios_NOT_MEASURED.csv',
            'task3a_lane1_top.log','task3a_lane4_top.log',
            'task3a_lane1_top_metrics.json','task3a_lane4_top_metrics.json',
            'task3a_lane1_top.v','task3a_lane4_top.v',
            'ERROR.txt'] + SOURCE_NAMES
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for name in keep:
            p = work / name
            if p.exists() and (ok or name != 'ERROR.txt'):
                z.write(p, arcname=name)
    print('Results ZIP:', output, 'bytes:', output.stat().st_size, flush=True)
    try:
        from google.colab import files
        files.download(str(output))
    except ImportError:
        pass


def main():
    ok = False
    output = Path.cwd() / NAME
    (ROOT / 'README_SCOPE.txt').write_text(
        'Task 3A: reproducible generic Yosys cell accounting and structural logic depth.\n'
        'Both lane designs use identical reduced RTL parameters (K_MAX=8, N_OUT=8, N_INPUTS=2, MAX_SEQ=4, MAX_DIM=8).\n'
        'Logic-node depth is NOT propagation delay. Generic cells are NOT physical silicon area.\n'
        'The clock-frequency scenarios are ASSUMPTIONS, not measured Fmax or verified timing.\n'
        'No power analysis was performed; TOPS/W cannot be computed and will not be reported.\n'
        'No technology Liberty, place-and-route parasitics, or Standard-Cell STA is included.\n'
        'No AXI/DRAM, functional softmax/masking/DeltaNet, calibrated model scales, or full Qwen inference.\n'
        'The original assignment requested Design Compiler. Permission to use Yosys is necessary.\n'
    )
    try:
        src = pick_zip()
        cases = validate_archive(src, ROOT)
        write_readback_data(ROOT, cases)
        yosys = ensure_yosys()
        ver = subprocess.run([yosys, '-V'], capture_output=True, text=True).stdout.strip()
        print('Yosys:', ver, flush=True)
        reports = [generic_synth(yosys, ROOT, lanes) for lanes in (1, 4)]
        with (ROOT / 'Task3A_summary.csv').open('w', newline='') as f:
            fields = ['design','lanes','K_MAX','N_OUT','N_INPUTS','MAX_SEQ','MAX_DIM',
                      'yosys_generic_cells','generic_flop_cells','topological_path_logic_nodes','yosys_check']
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader();w.writerows({k:r.get(k) for k in fields} for r in reports)
        print('\nSYNTHESIS COMPLETE:')
        for r in reports:
            print(' lanes', r['lanes'], '| generic cells:',r['yosys_generic_cells'],
                  '| flip-flops:',r['generic_flop_cells'],
                  '| structural path:',r['topological_path_logic_nodes'],flush=True)
        (ROOT / 'status.json').write_text(json.dumps({
            'stage':'3A', 'status':'PASS', 'yosys_version':ver,
            'cases_verified_from_task2j':48, 'synthesis_designs':2,
            'physical_area_measured':False, 'frequency_measured':False,
            'power_measured':False, 'energy_efficiency_measured':False
        },indent=2))
        ok = True
    except Exception:
        detail = traceback.format_exc()
        print(detail,flush=True)
        (ROOT / 'ERROR.txt').write_text(detail)
        (ROOT / 'status.json').write_text(json.dumps({'stage':'3A','status':'FAIL','error':detail[-1000:]},indent=2))
    finally:
        create_zip(ROOT, output, ok)
    if not ok:
        raise RuntimeError('Task 3A failed; inspect ERROR.txt inside ZIP.')

if __name__ == '__main__':
    main()

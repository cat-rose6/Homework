#!/usr/bin/env python3
"""Task 3G — SKY130HD technology mapping of the *same* verified Qwen RTL.

One-file Google Colab experiment (CPU only). Requests the successful Task 3B
ZIP as input, extracts byte-verified RTL from it, downloads official ORFS
SkyWater SKY130HD TT/25C/1.8V Liberty, and maps 1- and 4-lane wrappers with
Yosys. Generates cell-area metrics, netlists, reproducible OpenROAD Flow Scripts
starter inputs, and a results ZIP even on failure.

Scope is mapping + OPTIONAL pre-layout STA if a compatible OpenSTA binary already
exists. This run does NOT perform placement, CTS, routing, DRC, LVS, fabrication,
or silicon power/frequency measurement. ORFS setup files are a follow-up only.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import traceback
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

NAME = "Qwen35_Task3G_SKY130HD_Results.zip"
BASE = Path('/content') if Path('/content').is_dir() else Path.cwd()
WORK = BASE / 'Qwen35_Task3G_SKY130HD_Work'
SRC = WORK / 'rtl'
LIBNAME = 'sky130_fd_sc_hd__tt_025C_1v80.lib'
LIB_URLS = [
    'https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/master/flow/platforms/sky130hd/lib/' + LIBNAME,
    'https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/raw/refs/heads/master/flow/platforms/sky130hd/lib/' + LIBNAME,
]
COMMON = [
    'qwen35_gemv.v', 'qwen35_attention_matmul.v', 'qwen35_unified_top.v',
    'qwen35_requant_dequant.v', 'qwen35_unified_top_quant.v', 'qwen35_shared_io_top.v',
]
TOPS = [(1, 'task3a_lane1_top'), (4, 'task3a_lane4_top')]
NEEDED = COMMON + [top + '.v' for _, top in TOPS]
# Hashes obtained from the successful original Task 3B provenance manifest.
EXPECTED_RTL_SHA = {
    'qwen35_gemv.v': '6370db9fc6f8bd278c5445fd357a93fa7ea8fa964cdc364007a9ba520d3a0770',
    'qwen35_attention_matmul.v': '6234b47bad27d68e1dc015094e7da764a5882396f09405b07b6e60b391d7b50b',
    'qwen35_unified_top.v': '385e3581ffd21de25c4191807a98fe759b793982cebdb600c1e9976fe7f63a71',
    'qwen35_requant_dequant.v': '2aa46e00749c8a4c938474ac2b28a8239d7a9707e7c242e4bd6166a3a834dcbc',
    'qwen35_unified_top_quant.v': '0a47402c58d8318354ac49921ff63c73c04eec590352d840779cc442e5c416e2',
    'qwen35_shared_io_top.v': 'a1b72f122c17eefc93927f7c70f7cff97a9ff06fe4b74f6b432bcf97410e0fc8',
    'task3a_lane1_top.v': 'df2353689e770321f7c3d16745e7cd812eee7e2190590674f6d89d5a1d43c9e7',
    'task3a_lane4_top.v': '6983b256478cd8581bdf90dda7259567711ee9c4571d44cfaf70014df574bbb4',
}
# Correct value is checked against the archive itself (below); the explicit
# list exists so a different RTL revision cannot silently enter the study.


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def execute(command, log_name, timeout=1600, cwd=None):
    print('COMMAND:', ' '.join(map(str, command)), flush=True)
    try:
        done = subprocess.run(command, cwd=cwd or SRC, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors='replace', timeout=timeout)
        contents, rc = done.stdout, done.returncode
    except subprocess.TimeoutExpired as exc:
        contents = exc.stdout or b''
        if isinstance(contents, bytes):
            contents = contents.decode(errors='replace')
        contents += f'\nTIMEOUT after {timeout} seconds\n'
        rc = 124
    (WORK / log_name).write_text(contents, encoding='utf-8')
    print('Exit code', rc, 'log tail:', contents[-1100:], flush=True)
    if rc:
        raise RuntimeError(f'Command failed (exit {rc}). See {log_name}. Last lines:\n{contents[-2500:]}')
    return contents


def load_archive(path):
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:
            raise RuntimeError('Uploaded Task 3B ZIP is corrupted')
        missing = [f'rtl/{f}' for f in NEEDED if f'rtl/{f}' not in z.namelist()]
        if missing or 'status.json' not in z.namelist():
            raise RuntimeError('Missing source files/status from Task 3B ZIP: ' + repr(missing))
        old = json.loads(z.read('status.json'))
        if old.get('stage') != '3B' or old.get('status') != 'PASS_AREA_ONLY':
            raise RuntimeError('Provide the successful Task 3B Nangate45 synthesis ZIP')
        old_hashes = old.get('input', {}).get('source_sha256', {})
        actual = {}
        for f in NEEDED:
            data = z.read('rtl/' + f)
            actual[f] = sha(data)
            # Trusted source checksums are from original Task3B's Task3A manifest.
            if old_hashes.get(f) != actual[f]:
                raise RuntimeError('RTL source checksum differs from prior provenance: ' + f)
            if f in EXPECTED_RTL_SHA and EXPECTED_RTL_SHA[f] != actual[f]:
                raise RuntimeError('RTL differs from frozen verified source: ' + f)
            (SRC / f).write_bytes(data)
        (WORK / 'task3b_input_status.json').write_text(json.dumps(old, indent=2))
        return {'input_file_sha256': sha(path.read_bytes()), 'source_sha256': actual,
                'previous_technology': 'Nangate45',
                'previous_areas_um2': {x['top']: x.get('sum_liberty_cell_area') for x in old['designs']}}


def install_yosys_if_needed():
    if shutil.which('yosys'):
        return
    if not shutil.which('apt-get'):
        raise RuntimeError('Yosys not installed. Run in Google Colab (Ubuntu CPU runtime).')
    prefix = [] if os.geteuid() == 0 else ['sudo']
    execute(prefix + ['apt-get', 'update', '-qq'], 'apt_update.log', timeout=500, cwd=WORK)
    execute(prefix + ['apt-get', 'install', '-y', '-qq', 'yosys'], 'apt_yosys.log', timeout=600, cwd=WORK)
    if not shutil.which('yosys'):
        raise RuntimeError('Yosys was not found after apt installation')


def fetch_liberty():
    dest = SRC / LIBNAME
    if dest.exists() and dest.stat().st_size > 100000:
        return {'path': str(dest), 'sha256': sha(dest.read_bytes()), 'bytes': dest.stat().st_size,
                'source_url': 'existing verified file'}
    errors = []
    for url in LIB_URLS:
        try:
            print('Downloading SKY130HD Liberty:', url, flush=True)
            req = urllib.request.Request(url, headers={'User-Agent': 'Qwen35-SKY130-course-project'})
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = resp.read()
            if len(data) < 100000 or b'library' not in data[:10000] or b'sky130' not in data[:100000]:
                raise RuntimeError('Unexpected SKY130 liberty content/size')
            dest.write_bytes(data)
            return {'path': str(dest), 'sha256': sha(data), 'bytes': len(data), 'source_url': url}
        except Exception as exc:
            errors.append(f'{url}: {exc}')
    raise RuntimeError('Could not download SKY130HD Liberty:\n' + '\n'.join(errors))


def areas_from_lib(lib_text):
    starts = list(re.finditer(r'\bcell\s*\(\s*([^\)]+?)\s*\)\s*\{', lib_text))
    areas = {}
    for ix, match in enumerate(starts):
        section = lib_text[match.end():starts[ix+1].start() if ix+1 < len(starts) else len(lib_text)]
        before_pin = re.split(r'\bpin\s*\(', section, maxsplit=1)[0]
        found = re.search(r'\barea\s*:\s*([0-9.eE+\-]+)\s*;', before_pin)
        if found:
            areas[match.group(1).strip().strip('"')] = float(found.group(1))
    if len(areas) < 50:
        raise RuntimeError(f'SKY130 Liberty parsing found only {len(areas)} cells with area')
    return areas


def yosys_map(lane, top, lib_area):
    script = SRC / (top + '_sky130.ys')
    mapped_v = SRC / (top + '_sky130_mapped.v')
    mapped_json = SRC / (top + '_sky130_mapped.json')
    commands = [
        'read_liberty -lib -ignore_miss_func ' + LIBNAME,
        'read_verilog -sv ' + ' '.join(NEEDED),
        'hierarchy -check -top ' + top,
        'synth -top ' + top + ' -flatten -noabc',
        'dfflibmap -liberty ' + LIBNAME,
        'abc -liberty ' + LIBNAME,
        'clean -purge',
        'check -assert',
        'stat -liberty ' + LIBNAME,
        'write_verilog -noattr -noexpr ' + mapped_v.name,
        'write_json ' + mapped_json.name,
    ]
    script.write_text(';\n'.join(commands) + '\n', encoding='utf-8')
    execute(['yosys', '-s', str(script)], top + '_sky130_yosys.log', timeout=2400)
    net = json.loads(mapped_json.read_text())
    if top not in net.get('modules', {}):
        raise RuntimeError(f'Mapped JSON is missing top module {top}')
    mod = net['modules'][top]
    counts = Counter(cell['type'] for cell in mod['cells'].values())
    unmapped = {typ: num for typ, num in counts.items() if typ not in lib_area}
    if unmapped:
        raise RuntimeError('Unmapped/unsupported SKY130 cell types: ' + repr(unmapped))
    total_area = sum(lib_area[typ] * cnt for typ, cnt in counts.items())
    if total_area <= 0 or not counts:
        raise RuntimeError('Unrealistic zero cell area or zero mapped cells')
    out = {'design': top, 'lanes': lane, 'mapped_cells': sum(counts.values()),
           'liberty_area_um2': round(total_area, 6),
           'area_scope': 'sum of mapped SKY130HD standard-cell Liberty areas, pre-layout',
           'cell_types': dict(sorted(counts.items())),
           'mapped_verilog': str(mapped_v.relative_to(WORK)),
           'mapped_json': str(mapped_json.relative_to(WORK)),
           'mapped_verilog_sha256': sha(mapped_v.read_bytes()),
           'functional_gate_level_verification_performed_in_3G': False,
           'place_route_completed': False, 'silicon_measured': False}
    (WORK / (top + '_sky130_metrics.json')).write_text(json.dumps(out, indent=2))
    return out


def make_orfs_starter():
    """Produce starter config files only; OpenROAD is NOT run by this script."""
    base = WORK / 'OpenROAD_Flow_Starter'
    src_dest = base / 'designs' / 'src' / 'qwen35_sky130'
    src_dest.mkdir(parents=True, exist_ok=True)
    for f in NEEDED:
        shutil.copyfile(SRC / f, src_dest / f)
    for lane, top in TOPS:
        d = base / 'designs' / 'sky130hd' / ('qwen35_lane' + str(lane))
        d.mkdir(parents=True, exist_ok=True)
        config = f'''# ORFS SKY130HD design template; use in an installed OpenROAD-flow-scripts checkout.
# This file has NOT been executed or verified by OpenROAD.
export PLATFORM = sky130hd
export DESIGN_NAME = {top}
export DESIGN_NICKNAME = qwen35_lane{lane}
export VERILOG_FILES = $(sort $(wildcard $(DESIGN_HOME)/src/qwen35_sky130/*.v))
export SDC_FILE = $(DESIGN_HOME)/sky130hd/qwen35_lane{lane}/constraint.sdc
export CORE_UTILIZATION = 20
export PLACE_DENSITY = 0.30
'''
        sdc = '''# Illustrative 25 MHz target; not achieved or timing-closed.
# Do not interpret this as post-route signoff.
create_clock -name core_clk -period 40.0 [get_ports clk]
set_false_path -from [get_ports rst_n]
foreach pattern {cmd_valid cmd_op* k_length* weight_is_int4 seq_len* head_dim* requant_multiplier_q16* dequant_scale_q8* bus_valid bus_write bus_target* bus_addr* bus_wdata*} {
    set found [get_ports $pattern]
    if {[llength $found] > 0} {set_input_delay 2.0 -clock core_clk $found}
}
set_output_delay 2.0 -clock core_clk [all_outputs]
'''
        (d / 'config.mk').write_text(config)
        (d / 'constraint.sdc').write_text(sdc)
    (base / 'README.txt').write_text(
        'These are UNRUN starter files for the official OpenROAD-flow-scripts (ORFS) SKY130HD platform.\n'
        'They are NOT proof of floorplanning, placement, routing, DRC, LVS or chip fabrication.\n'
        '1. Install ORFS with its official Docker or native setup and SKY130HD platform.\n'
        '2. Copy the contents of OpenROAD_Flow_Starter/designs into ORFS/flow/designs.\n'
        '3. From ORFS/flow, run: make DESIGN_CONFIG=./designs/sky130hd/qwen35_lane1/config.mk\n'
        '4. Then, separately: make DESIGN_CONFIG=./designs/sky130hd/qwen35_lane4/config.mk\n'
        '5. Record log/version, floorplan/core dimensions, placement, route, DRC/LVS, and post-route STA.\n'
        '6. The target period 40 ns is illustrative; the design may not meet it.\n'
        'Reference: https://openroad-flow-scripts.readthedocs.io/en/latest/tutorials/FlowTutorial.html\n'
        'Large register-based buffers may make physical routing resource intensive.\n'
        'Check tool-specific SDC-port expansion and update constraints as needed.\n'
    )


def save_results_zip():
    out = BASE / NAME
    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(WORK.rglob('*')):
            if p.is_file() and p.name != LIBNAME:
                z.write(p, p.relative_to(WORK).as_posix())
    with zipfile.ZipFile(out) as z:
        if z.testzip() is not None:
            raise RuntimeError('Results archive failed integrity check')
    print('RESULTS ZIP:', out, 'bytes:', out.stat().st_size, flush=True)
    try:
        from google.colab import files
        files.download(str(out))
    except ImportError:
        pass


def main():
    WORK.mkdir(exist_ok=True, parents=True)
    SRC.mkdir(exist_ok=True, parents=True)
    status = {'stage': '3G', 'technology': 'SKY130HD TT 25C 1.8V',
              'status': 'ERROR', 'physical_design_completed': False,
              'physical_chip_required': False, 'full_Qwen_inference_implemented': False,
              'power_measured': False, 'achieved_TOPS_per_W': False,
              'critical_path_measured': False}
    try:
        from google.colab import files
        print('Upload the previous PASS archive: Qwen35_Task3B_Nangate45_TechMapping_Results.zip', flush=True)
        uploaded = files.upload()
        found = [Path(f) for f in uploaded if f.lower().endswith('.zip')]
        if len(found) != 1:
            raise RuntimeError('Upload exactly one Task 3B results ZIP')
        status['input'] = load_archive(found[0])
        install_yosys_if_needed()
        status['yosys_version'] = subprocess.check_output(['yosys', '-V'], text=True).strip()
        status['library'] = fetch_liberty()
        lib_areas = areas_from_lib((SRC / LIBNAME).read_text(errors='replace'))
        status['liberty_cell_count_with_areas'] = len(lib_areas)
        measurements = []
        for lane, top in TOPS:
            print('Mapping SKY130HD:', top, flush=True)
            metrics = yosys_map(lane, top, lib_areas)
            measurements.append(metrics)
            print('PASS:', top, metrics['mapped_cells'], 'cells; cell area', metrics['liberty_area_um2'], 'µm²', flush=True)
        with (WORK / 'Task3G_SKY130HD_Area_Summary.csv').open('w', newline='') as fp:
            writer = csv.writer(fp)
            writer.writerow(['top', 'lanes', 'sky130hd_cells', 'sky130hd_cell_area_um2',
                             'scope', 'timing_measured', 'power_measured', 'placed_routed'])
            for m in measurements:
                writer.writerow([m['design'], m['lanes'], m['mapped_cells'], m['liberty_area_um2'],
                                 'pre-layout cell-sum', False, False, False])
        make_orfs_starter()
        status['designs'] = measurements
        status['status'] = 'PASS_SKY130_MAPPED_AREA_ONLY'
        (WORK / 'README_INTERPRETATION.txt').write_text(
            'Task 3G: two reduced-buffer RTL hardware configurations synthesized to SKY130HD TT 25C/1.8V.\n'
            'Only technology-mapped standard-cell area is evaluated. No placement/routing or fabrication.\n'
            'Do not compare raw SKY130HD and Nangate45 absolute areas as if the same process/conditions.\n'
            'No verified Fmax, post-layout core area, clock-tree power, real workload energy, or TOPS/W.\n'
            'Yosys mapped netlist is NOT verified by gate-level simulation in this step.\n'
            'The ORFS configuration files are intended for a follow-up physical-design experiment.\n'
            'The lecturer has reportedly accepted Qwen3.5 and open-source EDA substitutions.\n'
        )
    except Exception:
        error = traceback.format_exc()
        (WORK / 'ERROR.txt').write_text(error)
        print('TASK 3G FAILED:', error[-4500:], flush=True)
    finally:
        (WORK / 'status.json').write_text(json.dumps(status, indent=2))
        save_results_zip()
    if status['status'] != 'PASS_SKY130_MAPPED_AREA_ONLY':
        raise RuntimeError('Task 3G did not finish. Open ERROR.txt in downloaded ZIP.')


if __name__ == '__main__':
    main()

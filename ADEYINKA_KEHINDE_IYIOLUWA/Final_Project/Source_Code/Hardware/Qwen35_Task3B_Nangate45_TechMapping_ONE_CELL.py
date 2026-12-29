#!/usr/bin/env python3
"""Task 3B: library-mapped cell area, NOT post-layout ASIC PPA.

Inputs: user-supplied Task 3A ZIP (already verified generic synthesis).
Targets: Task3A reduced-memory one-lane and four-lane wrappers.
Backend: Yosys + Nangate45 typical Liberty (OpenROAD reference library).
Writes reproducible manifests, logs, cell-count and mapped area metrics.
No physical Fmax, watts, timing closure or TOPS/W asserted.
"""
from __future__ import annotations
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import traceback
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

NAME = "Qwen35_Task3B_Nangate45_TechMapping_Results.zip"
BASE = Path('/content') if Path('/content').is_dir() else Path.cwd()
OUT = BASE / 'Qwen35_Task3B_Work'
SRC = OUT / 'rtl'
LIBNAME = 'NangateOpenCellLibrary_typical.lib'
LIBURL = 'https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/master/flow/platforms/nangate45/lib/' + LIBNAME
TOPS = [(1,'task3a_lane1_top'), (4,'task3a_lane4_top')]
COMMON = [
    'qwen35_gemv.v', 'qwen35_attention_matmul.v', 'qwen35_unified_top.v',
    'qwen35_requant_dequant.v', 'qwen35_unified_top_quant.v', 'qwen35_shared_io_top.v',
]
NEEDED = COMMON + [t+'.v' for _,t in TOPS]


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def run(cmd: list[str], log: Path, timeout: int = 1500) -> str:
    with log.open('w', encoding='utf-8') as fp:
        fp.write('COMMAND: ' + ' '.join(cmd) + '\n\n')
        fp.flush()
        p = subprocess.run(cmd, stdout=fp, stderr=subprocess.STDOUT, text=True, timeout=timeout, cwd=str(SRC))
    contents = log.read_text(encoding='utf-8', errors='replace')
    if p.returncode:
        raise RuntimeError(f'Command failed (exit {p.returncode}): '+ ' '.join(cmd) + '\n' + contents[-3500:])
    return contents


def extract_archive(zip_path: Path):
    with zipfile.ZipFile(zip_path) as z:
        bad = z.testzip()
        if bad:
            raise RuntimeError('Corrupt member in uploaded ZIP: '+bad)
        names = set(z.namelist())
        missing = [n for n in NEEDED + ['status.json','Task3A_summary.csv'] if n not in names]
        if missing:
            raise RuntimeError('Missing files from exact Task 3A archive: '+repr(missing))
        st=json.loads(z.read('status.json'))
        if st.get('status')!='PASS' or st.get('stage')!='3A':
            raise RuntimeError('Source ZIP does not report Task 3A PASS')
        for n in NEEDED:
            (SRC/n).write_bytes(z.read(n))
        (OUT/'task3a_uploaded_summary.csv').write_bytes(z.read('Task3A_summary.csv'))
        return {'archive_sha256':sha256(zip_path.read_bytes()),'source_sha256':{n:sha256((SRC/n).read_bytes()) for n in NEEDED},'task3a_status':st}


def get_lib():
    dest=SRC/LIBNAME
    if not dest.exists() or dest.stat().st_size < 50000:
        req=urllib.request.Request(LIBURL, headers={'User-Agent':'Qwen35-educational-EDA-experiment'})
        with urllib.request.urlopen(req,timeout=100) as response:
            data=response.read()
        if len(data)<50000 or b'library' not in data[:100000]:
            raise RuntimeError('Library download was empty or unexpectedly small')
        dest.write_bytes(data)
    return {'url':LIBURL, 'sha256':sha256(dest.read_bytes()), 'bytes':dest.stat().st_size}


def liberty_cell_areas(text: str):
    # Full-cell sections are delimited by the start of the next cell; the
    # area attribute is a cell-level attribute, not a pin-level attribute.
    starts=list(re.finditer(r'\bcell\s*\(\s*([^\)]+?)\s*\)\s*\{',text))
    areas={}
    for i,m in enumerate(starts):
        segment=text[m.end():(starts[i+1].start() if i+1<len(starts) else len(text))]
        head=re.split(r'\bpin\s*\(',segment,maxsplit=1)[0]
        area=re.search(r'\barea\s*:\s*([0-9.eE+\-]+)\s*;',head)
        if area:
            areas[m.group(1).strip().strip('"')]=float(area.group(1))
    if len(areas)<50:
        raise RuntimeError(f'Parsed only {len(areas)} standard-cell areas; check Liberty format')
    return areas


def synthesis(top: str, lib_areas: dict):
    out_json=SRC/(top+'_mapped.json')
    out_v=SRC/(top+'_mapped.v')
    # Same design and parameters; only lanes are different. No timing target
    # is imposed: this is unconstrained, pre-layout technology mapping.
    steps=[
        'read_liberty -lib -ignore_miss_func '+LIBNAME,
        'read_verilog -sv ' + ' '.join(NEEDED),
        'hierarchy -check -top '+top,
        'synth -top '+top+' -flatten -noabc',
        'dfflibmap -liberty '+LIBNAME,
        'abc -liberty '+LIBNAME,
        'clean -purge',
        'check -assert',
        'stat -liberty '+LIBNAME,
        'write_verilog -noattr -noexpr '+out_v.name,
        'write_json '+out_json.name,
    ]
    log=OUT/(top+'_mapped_yosys.log')
    run(['yosys','-p','; '.join(steps)],log)
    net=json.loads(out_json.read_text())
    if top not in net.get('modules',{}):
        raise RuntimeError(f'Yosys mapped netlist has no top module {top}')
    mod=net['modules'][top]
    counts=Counter(c.get('type') for c in mod.get('cells',{}).values())
    unknown={k:v for k,v in counts.items() if k not in lib_areas}
    if unknown:
        raise RuntimeError('Unmapped or unknown cell types: '+repr(unknown))
    mapped=sum(counts.values())
    # Liberty "area" is normally given in square micrometers for this library,
    # but not a placed/routed core area. The liberty cell area is trusted.
    area=sum(counts[c]*lib_areas[c] for c in counts)
    return {'top':top,'mapped_cell_instances':mapped,'sum_liberty_cell_area':round(area,6),
            'area_unit':'Nangate45 library cell area (nominal um^2), pre-layout',
            'cell_counts':dict(sorted(counts.items())),
            'netlist_json':out_json.name,'netlist_verilog':out_v.name,
            'yosys_check':'PASS','sta_completed':False,
            'measured_frequency_MHz':None,'power_mW':None,'TOPS_per_W':None}


def save_zip():
    zpath=BASE/NAME
    with zipfile.ZipFile(zpath,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for f in sorted(OUT.rglob('*')):
            if f.is_file() and f.name!=LIBNAME:
                z.write(f,f.relative_to(OUT))
    print('RESULTS ZIP:',zpath,'bytes=',zpath.stat().st_size,flush=True)
    try:
        from google.colab import files
        files.download(str(zpath))
    except ImportError:
        pass


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    SRC.mkdir(exist_ok=True,parents=True)
    status={'stage':'3B','status':'ERROR','experimental_scope':'Nangate45 typical, unconstrained library-mapped cell area only',
            'Fmax_measured':False,'power_measured':False,'TOPS_per_W_measured':False}
    try:
        try:
            from google.colab import files
        except ImportError:
            raise RuntimeError('Please run this launcher in Google Colab.')
        print('Upload the PASS ZIP named Qwen35_Task3A_Yosys_Baseline_Results.zip',flush=True)
        uploaded=files.upload()
        candidates=[Path(n) for n in uploaded if n.lower().endswith('.zip')]
        if len(candidates)!=1:
            raise RuntimeError('Upload exactly one Task 3A results ZIP.')
        status['input']=extract_archive(candidates[0])
        if not shutil.which('yosys'):
            print('Installing Yosys in Colab CPU runtime...',flush=True)
            run(['apt-get','update','-qq'],OUT/'apt_update.log',timeout=480)
            run(['apt-get','install','-y','-qq','yosys'],OUT/'apt_yosys.log',timeout=480)
        status['yosys_version']=subprocess.check_output(['yosys','-V'],text=True).strip()
        status['library']=get_lib()
        areas=liberty_cell_areas((SRC/LIBNAME).read_text(errors='replace'))
        status['area_count_in_library']=len(areas)
        summary=[]
        for lane,top in TOPS:
            print('Technology mapping lanes=',lane,flush=True)
            d=synthesis(top,areas)
            d['lanes']=lane
            (OUT/(top+'_metrics.json')).write_text(json.dumps(d,indent=2))
            summary.append(d)
            print('PASS',top,'mapped cells',d['mapped_cell_instances'],'sum of library cell areas',d['sum_liberty_cell_area'],flush=True)
        with (OUT/'Task3B_summary.csv').open('w',newline='') as fp:
            w=csv.writer(fp)
            w.writerow(['design','lanes','mapped_cell_instances','liberty_cell_area_um2','mapping_check','timing_measured','power_measured'])
            for d in summary:
                w.writerow([d['top'],d['lanes'],d['mapped_cell_instances'],d['sum_liberty_cell_area'],'PASS','NO','NO'])
        status['designs']=summary
        status['status']='PASS_AREA_ONLY'
        (OUT/'README_SCOPE.txt').write_text(
            'Task 3B: library-mapped standard-cell area estimate, using Yosys and the OpenROAD Nangate45 typical Liberty.\n'
            'Library cell area sums describe a technology-mapped netlist, NOT physical post-layout core area or fabricated silicon.\n'
            'This is an illustrative 45nm open reference library, not the lecturer-provided foundry PDK.\n'
            'Identical reduced-buffer top-level parameters inherited from Task 3A. No full-size Qwen inference.\n'
            'No timing constraints, static timing analysis, power analysis, or energy efficiency measurement.\n'
            'Do not interpret the mapped results as clock frequency, watts, or TOPS/W.\n'
            'Yosys substitution for Design Compiler and Qwen3.5 for the project model require lecturer approval.\n'
            'For credible timing next: use OpenSTA with actual clocks, I/O delays, Liberty and SDC, eventually extracted parasitics.\n'
        )
        try:
            import matplotlib.pyplot as plt
            fig,ax=plt.subplots(figsize=(6,3.8))
            ax.bar(['1 lane','4 lanes'],[d['sum_liberty_cell_area'] for d in summary])
            ax.set_ylabel('Sum of Nangate45 Liberty cell areas (µm²)')
            ax.set_title('Pre-layout technology-mapped cell area')
            fig.tight_layout()
            fig.savefig(OUT/'mapped_cell_area_comparison.png',dpi=180)
            plt.close(fig)
        except Exception as e:
            (OUT/'optional_plot_error.txt').write_text(repr(e))
    except Exception:
        (OUT/'ERROR.txt').write_text(traceback.format_exc())
        print(traceback.format_exc()[-4500:],flush=True)
    finally:
        (OUT/'status.json').write_text(json.dumps(status,indent=2))
        save_zip()
    if status['status']!='PASS_AREA_ONLY':
        raise RuntimeError('Task 3B did not finish; open ERROR.txt inside the downloaded ZIP.')

if __name__=='__main__':
    main()

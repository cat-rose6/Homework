#!/usr/bin/env python3
"""Task 3D — OpenSTA hypothetical activity-based power sensitivity study.

Six scenarios (1/4 lane x assumed 0.02, 0.10, 0.30 input transitions/cycle)
for unchanged Task 3B Nangate45 netlists. Source-build/reuse OpenSTA in Colab.
Corrected version: defines final result packaging/download and emits an activity
convergence and annotation audit. Values are exploratory, never measured power.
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
import tarfile
import tempfile
import time
import traceback
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

NAME = "Qwen35_Task3D_Activity_Power_Results.zip"
WORK = Path("/content/Qwen35_Task3D_Work" if Path("/content").exists() else "./Qwen35_Task3D_Work").resolve()
OUT = WORK / "results"
ROOT = WORK / "input"
ARCHIVE_NAME = "Qwen35_Task3B_Nangate45_TechMapping_Results.zip"
LIBNAME = "NangateOpenCellLibrary_typical.lib"
LIBRARY_URLS = [
 "https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/master/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib",
 "https://raw.githubusercontent.com/The-OpenROAD-Project/alpha-release/master/flow/platforms/nangate45/NangateOpenCellLibrary_typical.lib",
]
EXPECTED_LIBRARY_SHA256 = "8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1"
CLOCK_PERIOD_NS = 10.0
INPUT_DELAY_MAX_NS = 1.0
INPUT_DELAY_MIN_NS = 0.2
OUTPUT_DELAY_MAX_NS = 1.0
OUTPUT_DELAY_MIN_NS = 0.0
CLOCK_UNCERTAINTY_NS = 0.1
INPUT_TRANSITION_NS = 0.05
OUTPUT_LOAD_PF = 0.010
TOPS = ("task3a_lane1_top", "task3a_lane4_top")
SOURCE_NOTE = "Task3B mapped Verilog under rtl/; no remapping or RTL changes in Task3C."


def sha256(data):
 return hashlib.sha256(data).hexdigest()


def run(cmd, filename, timeout=600, cwd=None):
 print("COMMAND:", " ".join(map(str, cmd)), flush=True)
 try:
  p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                     text=True, errors="replace", timeout=timeout, cwd=cwd or WORK)
  s = p.stdout
  rc = p.returncode
 except subprocess.TimeoutExpired as e:
  s = (e.stdout or b"")
  if isinstance(s, bytes): s = s.decode(errors="replace")
  s += f"\nTIMEOUT after {timeout} seconds\n"
  rc = 124
 (OUT / filename).write_text(s, encoding="utf-8")
 print("Exit code:", rc, "; tail:\n", s[-1500:], flush=True)
 return rc, s


def ensure_tool():
 cache_tool = Path("/content/Qwen35_OpenSTA_BuildCache/OpenSTA/build/sta" if Path("/content").exists() else str(Path.home()/".cache"/"qwen35_opensta"/"OpenSTA"/"build"/"sta"))
 if cache_tool.is_file() and os.access(cache_tool, os.X_OK):
  print("Reusing working OpenSTA build from Task3C:", cache_tool, flush=True)
  return "sta", str(cache_tool)
 """Use an installed STA; otherwise build official OpenSTA on Ubuntu 24.04.

 Colab's default Ubuntu apt repositories commonly do NOT provide a package
 named `opensta` or `openroad`. We therefore install only documented build
 dependencies using apt and build the official Parallax OpenSTA source.
 """
 for name in ("sta", "opensta", "openroad"):
  path = shutil.which(name)
  if path:
   print("Found STA tool:", path, flush=True)
   return name, path

 if not shutil.which("apt-get"):
  raise RuntimeError("An STA executable was not found. The source-build fallback needs an Ubuntu/Colab runtime with apt-get.")
 prefix = [] if os.geteuid() == 0 else ["sudo"]
 if prefix and not shutil.which("sudo"):
  raise RuntimeError("Building OpenSTA needs permission to install compiler dependencies.")

 # Official OpenSTA Ubuntu 24.04 Dockerfile documents the dependencies and
 # CUDD 3.0.0 dependency: https://github.com/parallaxsw/OpenSTA
 packages = ["git", "ca-certificates", "build-essential", "cmake", "tcl-dev",
             "swig", "bison", "flex", "automake", "autoconf", "libtool",
             "libeigen3-dev", "libfmt-dev", "zlib1g-dev", "pkg-config"]
 rc, _ = run(prefix + ["apt-get", "update", "-qq"], "apt_update_build.log", timeout=480)
 if rc:
  raise RuntimeError("apt update failed; inspect apt_update_build.log")
 rc, _ = run(prefix + ["apt-get", "install", "-y", "-qq"] + packages,
             "apt_install_build_dependencies.log", timeout=720)
 if rc:
  raise RuntimeError("Installing the OpenSTA build dependencies failed; inspect apt_install_build_dependencies.log")

 # Keep the built tool outside the results workspace so a rerun in the same
 # Colab session does not repeat the expensive compilation.
 cache = Path("/content/Qwen35_OpenSTA_BuildCache" if Path("/content").exists()
              else str(Path.home() / ".cache" / "qwen35_opensta"))
 cache.mkdir(parents=True, exist_ok=True)
 sta_exe = cache / "OpenSTA" / "build" / "sta"
 if sta_exe.is_file() and os.access(sta_exe, os.X_OK):
  print("Reusing previously built official OpenSTA:", sta_exe, flush=True)
  return "sta", str(sta_exe)

 # CUDD 3.0.0 has an old generated Makefile that can demand `aclocal-1.14`.
 # Colab provides a newer Automake: regenerate *before* configure/build.
 # Prefer reusing a successful previous build in the current runtime.
 def cudd_built(root):
  return (root / "cudd" / ".libs" / "libcudd.a").is_file()

 git_cudd = cache / "cudd-3.0.0"
 release_cudd = cache / "cudd-release-3.0.0"
 if cudd_built(git_cudd):
  cudd = git_cudd
 elif cudd_built(release_cudd):
  cudd = release_cudd
 else:
  cudd = None
  # If an earlier Task3C run cloned CUDD, repair that exact checkout.
  if git_cudd.exists():
   print("Repairing existing CUDD checkout using the installed Automake.", flush=True)
   rc, _ = run(["autoreconf", "--force", "--install", "--verbose"],
               "cudd_autoreconf_modern.log", timeout=480, cwd=git_cudd)
   if rc == 0:
    rc, _ = run(["bash", "-lc", "./configure"],
                "cudd_configure_modern.log", timeout=300, cwd=git_cudd)
    if rc == 0:
     rc, _ = run(["make", "-j", "2"],
                 "cudd_make_modern.log", timeout=1200, cwd=git_cudd)
     if rc == 0 and cudd_built(git_cudd):
      cudd = git_cudd
   if cudd is None:
    print("Git CUDD repair did not complete; trying the official-release recipe used by OpenSTA.", flush=True)

  if cudd is None:
   # OpenSTA's Dockerfile.ubuntu24.04 uses this CUDD v3.0.0 *release tarball*.
   # Tarball distributions include consistent Autotools build artifacts and
   # avoid the git-checkout file timestamp regeneration trap.
   url = "https://github.com/davidkebo/cudd/releases/download/v3.0.0/cudd-3.0.0.tar.gz"
   archive_path = cache / "cudd-3.0.0-release.tar.gz"
   if not release_cudd.exists():
    if not archive_path.exists():
     try:
      print("Retrieving packaged CUDD 3.0.0 release:", url, flush=True)
      req = urllib.request.Request(url, headers={"User-Agent": "Qwen35-Task3C-OpenSTA/2.0"})
      with urllib.request.urlopen(req, timeout=180) as response:
       data = response.read()
      if len(data) < 100_000:
       raise RuntimeError("The downloaded CUDD archive is unexpectedly small.")
      archive_path.write_bytes(data)
      (OUT / "cudd_release_download.json").write_text(json.dumps({
       "url": url, "bytes": len(data), "sha256": sha256(data)}, indent=2))
     except Exception as e:
      raise RuntimeError("Could not download CUDD release tarball; see cudd_autoreconf_modern.log if present. "
                         "Release download error: " + str(e)) from e
    with tempfile.TemporaryDirectory(prefix="qwen_cudd_extract_", dir=cache) as tmp:
     tdir = Path(tmp).resolve()
     with tarfile.open(archive_path, "r:gz") as tf:
      for item in tf.getmembers():
       target = (tdir / item.name).resolve()
       if not target.is_relative_to(tdir):
        raise RuntimeError("Unsafe path inside downloaded CUDD tarball")
       if item.issym() or item.islnk() or item.isdev():
        raise RuntimeError("Unsupported link/device in CUDD tarball")
      # The archive comes from the source-recipe used by the OpenSTA project.
      tf.extractall(tdir, filter="data")
     roots = [p for p in tdir.iterdir() if p.is_dir() and (p / "configure").is_file()]
     if len(roots) != 1:
      raise RuntimeError("CUDD release archive does not contain one expected source root")
     shutil.move(str(roots[0]), str(release_cudd))
   rc, _ = run(["bash", "-lc", "./configure"],
               "cudd_release_configure.log", timeout=300, cwd=release_cudd)
   if rc:
    raise RuntimeError("CUDD release configure failed; inspect cudd_release_configure.log")
   rc, _ = run(["make", "-j", "2"],
               "cudd_release_make.log", timeout=1200, cwd=release_cudd)
   if rc or not cudd_built(release_cudd):
    raise RuntimeError("CUDD release compilation failed; inspect cudd_release_make.log")
   cudd = release_cudd

 print("CUDD 3.0.0 built successfully:", cudd, flush=True)

 sta_src = cache / "OpenSTA"
 if not sta_src.exists():
  rc, _ = run(["git", "clone", "--depth", "1",
              "https://github.com/parallaxsw/OpenSTA.git", str(sta_src)],
              "clone_opensta.log", timeout=360)
  if rc:
   raise RuntimeError("Could not clone official OpenSTA source; inspect clone_opensta.log")
 build = sta_src / "build"
 build.mkdir(parents=True, exist_ok=True)
 rc, _ = run(["cmake", "-S", str(sta_src), "-B", str(build),
              "-DCMAKE_BUILD_TYPE=Release", "-DCUDD_DIR=" + str(cudd),
              "-DUSE_TCL_READLINE=OFF"],
             "opensta_cmake.log", timeout=400)
 if rc:
  raise RuntimeError("OpenSTA CMake configuration failed; inspect opensta_cmake.log")
 jobs = str(min(4, max(1, os.cpu_count() or 2)))
 rc, _ = run(["cmake", "--build", str(build), "--parallel", jobs],
             "opensta_build.log", timeout=1500)
 if rc or not sta_exe.is_file():
  raise RuntimeError("OpenSTA build did not produce the STA executable; inspect opensta_build.log")
 rc, info = run([str(sta_exe), "-version"], "opensta_version.log", timeout=30)
 # Some versions print their version even when invoked differently; the
 # presence of the compiled binary is the criterion, full STA is checked next.
 print("Official OpenSTA source build ready:", sta_exe, flush=True)
 return "sta", str(sta_exe)

def download_liberty(expected_sha):
 path = ROOT / LIBNAME
 if path.is_file() and sha256(path.read_bytes()) == expected_sha:
  return path
 failures = []
 for url in LIBRARY_URLS:
  for attempt in (1, 2):
   try:
    print("Retrieving Nangate45 library:", url, "attempt", attempt, flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Qwen35-Task3C-STA/1.0"})
    with urllib.request.urlopen(req, timeout=90) as r:
     data = r.read()
    digest = sha256(data)
    if digest != expected_sha:
     failures.append(f"URL {url}: SHA-256 mismatch (got {digest}; expected {expected_sha})")
     break
    path.write_bytes(data)
    print("Nangate45 library verified:", len(data), "bytes; SHA-256", digest)
    return path
   except Exception as e:
    failures.append(f"{url} attempt {attempt}: {type(e).__name__}: {e}")
 raise RuntimeError("Could not obtain the exact Nangate45 library used in Task3B.\n" + "\n".join(failures))


def get_uploaded_archive():
 path = Path(ARCHIVE_NAME)
 if path.is_file(): return path.resolve()
 matches = list(Path("/content").glob("Qwen35_Task3B_Nangate45_TechMapping_Results*.zip")) if Path("/content").exists() else []
 if len(matches) == 1: return matches[0].resolve()
 try:
  from google.colab import files
 except ImportError as e:
  raise RuntimeError("Upload the previous Task3B results ZIP to the working directory.") from e
 print("\nUpload the SUCCESSFUL Task3B ZIP (not Task3A):", ARCHIVE_NAME, flush=True)
 uploaded = files.upload()
 items = [Path(p).resolve() for p in uploaded if p.lower().endswith(".zip")]
 if len(items) != 1:
  raise ValueError("Please upload exactly one Task3B results ZIP.")
 return items[0]


def read_and_verify(archive):
 with zipfile.ZipFile(archive) as z:
  names = set(z.namelist())
  for required in ("status.json", "Task3B_summary.csv"):
   if required not in names: raise RuntimeError("Not a Task3B archive: missing " + required)
  status = json.loads(z.read("status.json"))
  if status.get("stage") != "3B" or status.get("status") != "PASS_AREA_ONLY":
   raise RuntimeError("Task3B archive is not the previously verified PASS_AREA_ONLY result.")
  prev_lib = status.get("library", {})
  if prev_lib.get("sha256") != EXPECTED_LIBRARY_SHA256:
   raise RuntimeError("Task3B library checksum differs from frozen library expectation.")
  designs = {d.get("top"):d for d in status["designs"]}
  summary = {}
  for top in TOPS:
   if top not in designs: raise RuntimeError("Missing mapped top: " + top)
   path = f"rtl/{top}_mapped.v"
   if path not in names: raise RuntimeError("Missing mapped Verilog: " + path)
   raw = z.read(path)
   if not raw.startswith(b"/* Generated by Yosys"):
    raise RuntimeError("Unexpected netlist source: " + path)
   if not re.search(rb"(?m)^module\s+" + top.encode() + rb"\(", raw):
    raise RuntimeError("Top module name not present in the mapped netlist: " + top)
   if b"DFF_X1" not in raw or b"DFFR_X1" not in raw:
    raise RuntimeError("Unexpected mapped flip-flop implementation: " + top)
   (ROOT / f"{top}_mapped.v").write_bytes(raw)
   summary[top] = {"input_netlist_sha256":sha256(raw),
                   "mapped_cell_instances": designs[top]["mapped_cell_instances"],
                   "cell_area_um2":designs[top]["sum_liberty_cell_area"]}
  (OUT / "Task3B_source_status.json").write_text(json.dumps(status, indent=2))
 return summary


def make_sdc():
 # The shared bus and controller use the exact same timing assumptions in both designs.
 # Reset is asynchronous, hence excluded from functional input->register setup checks.
 text = f"""# TASK 3D — illustrative, PRE-LAYOUT Nangate45 typical corner constraints
# Design is NOT routed: no SPEF, extracted wires, CTS or clock insertion model.
# Time unit: ns; capacitance unit: pF (according to Nangate45 Liberty).
create_clock -name core_clk -period {CLOCK_PERIOD_NS} [get_ports clk]
set_clock_uncertainty -setup {CLOCK_UNCERTAINTY_NS} [get_clocks core_clk]
set_false_path -from [get_ports rst_n]
# Nonclock, nonreset primary inputs; wildcard matches bus bit ports.
foreach name {{cmd_valid cmd_op k_length weight_is_int4 seq_len head_dim requant_multiplier_q16 dequant_scale_q8 bus_valid bus_write bus_target bus_addr bus_wdata}} {{
    set p [get_ports ${{name}}*]
    set_input_delay -max {INPUT_DELAY_MAX_NS} -clock core_clk $p
    set_input_delay -min {INPUT_DELAY_MIN_NS} -clock core_clk $p
    set_input_transition {INPUT_TRANSITION_NS} $p
}}
set_output_delay -max {OUTPUT_DELAY_MAX_NS} -clock core_clk [all_outputs]
set_output_delay -min {OUTPUT_DELAY_MIN_NS} -clock core_clk [all_outputs]
set_load {OUTPUT_LOAD_PF} [all_outputs]
"""
 (OUT / "Task3D_constraints.sdc").write_text(text, encoding="utf-8")
 return text




# Task 3D is a sensitivity analysis, not a waveform-annotated power measurement.
# 0.02, 0.10, 0.30 transitions per clock period are hypothetical input assumptions.
ACTIVITIES = (0.02, 0.10, 0.30)
EXPECTED_3C_NETLIST_HASHES = {
 "task3a_lane1_top":"24b7e9d553a754cb0e0245b60d4067394f3922856fbe1972024cec4f60edf5bf",
 "task3a_lane4_top":"86ce8a7c9b8f60f94ba6d66fb5dd8b5312840fb2c701e418905f06004c96e8e3",
}
PWR_FLOAT = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"

def make_power_tcl(top, activity):
 tag=f"{top}_activity_{str(activity).replace('.','p')}"
 tcl=f'''# OpenSTA Task 3D; hypothetical switching activity only (not VCD/SAIF).
if {{[catch {{
    read_liberty {ROOT / LIBNAME}
    read_verilog {ROOT / (top + '_mapped.v')}
    link_design -no_black_boxes {top}
    read_sdc {OUT / 'Task3D_constraints.sdc'}
    puts "TASK3D_REPORT_BEGIN {tag}"
    report_units
    set_power_activity -input -activity {activity} -duty 0.5
    report_activity_annotation
    report_power -digits 9
    puts "TASK3D_REPORT_END {tag}"
}} errmsg options]}} {{
    puts stderr "TASK3D_ERROR: $errmsg"
    exit 2
}}
'''
 (OUT/f'{tag}.tcl').write_text(tcl)
 return tag, OUT/f'{tag}.tcl'

def parse_power(log,tag):
 if f'TASK3D_REPORT_END {tag}' not in log:
  raise RuntimeError(f'OpenSTA did not finish power report {tag}')
 if re.search(r'(?im)^\s*(?:Error:|TASK3D_ERROR:)', log):
  raise RuntimeError(f'OpenSTA reported an error for {tag}')
 m=re.search(r'(?m)^\s*Total\s+'+r'\s+'.join([PWR_FLOAT]*4)+r'\s+(?:100(?:\.0)?%|100(?:\.0)?|\d+(?:\.\d+)?%)',log)
 if not m:
  # total line normally contains percentages but versions may omit percentage
  m=re.search(r'(?m)^\s*Total\s+'+r'\s+'.join([PWR_FLOAT]*4)+r'(?:\s|$)',log)
 if not m:
  raise RuntimeError(f'Could not parse OpenSTA Total power row for {tag}. Check log.')
 i,s,l,t=[float(x) for x in m.groups()]
 if not all(__import__('math').isfinite(x) and x >=0 for x in (i,s,l,t)):
  raise RuntimeError('Invalid or non-finite OpenSTA power result')
 if t <= 0 or abs((i+s+l)-t) > max(1e-6,0.02*t):
  raise RuntimeError(f'Total power components do not reconcile for {tag}: {i} {s} {l} {t}')
 return dict(internal_W=i,switching_W=s,leakage_W=l,total_W=t,internal_mW=i*1000,switching_mW=s*1000,leakage_mW=l*1000,total_mW=t*1000)



def power_quality_audit(result_folder):
 """Record numerical completion separately from suitability for power claims."""
 audit = {
  'stage': '3D',
  'evidence_scope': 'OpenSTA hypothetical primary-input activity scenarios, not simulated workload activity',
  'activity_traces_provided': False,
  'measured_workload_power': False,
  'silicon_power': False,
  'tops_per_watt_achieved': False,
  'reports': [],
 }
 for top in TOPS:
  for activity in ACTIVITIES:
   tag=f"{top}_activity_{str(activity).replace('.','p')}"
   name=tag+'.log'
   p=result_folder/name
   if not p.exists():
    audit['reports'].append({'file': name, 'exists': False})
    continue
   content=p.read_text(encoding='utf-8',errors='replace')
   warn=re.findall(r'(?m)^Warning\s+\d+:\s*.*$', content)
   annotate=re.findall(r'(?m)^\s*unannotated\s+(\d+)',content)
   audit['reports'].append({
    'file':name, 'exists':True,
    'report_completed': f'TASK3D_REPORT_END {tag}' in content,
    'warnings': warn,
    'activity_propagation_nonconverged':any('did not converge' in w.lower() for w in warn),
    'unannotated_reported_count':int(annotate[-1]) if annotate else None,
   })
 audit['scenario_log_count'] = sum(r['exists'] for r in audit['reports'])
 audit['nonconverged_scenario_count'] = sum(r.get('activity_propagation_nonconverged',False) for r in audit['reports'])
 audit['all_six_reports_completed'] = all(r.get('report_completed',False) for r in audit['reports'])
 audit['quality_decision'] = ('EXPLORATORY_ONLY_ACTIVITY_PROPAGATION_NONCONVERGED'
                              if audit['nonconverged_scenario_count'] else
                              'SCENARIO_ONLY_NO_WORKLOAD_ACTIVITY')
 audit['interpretation'] = (
  'Numerical scenario outputs are preserved for auditing, but an OpenSTA '
  'register-activity non-convergence warning makes their use as validated '
  'design power or achieved TOPS/W inappropriate.' if audit['nonconverged_scenario_count']
  else 'Activity inputs are hypothetical; no real workload toggling was measured.'
 )
 (result_folder/'Task3D_quality_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
 return audit


def package_and_download():
 """Always zip the complete results, including errors, then download in Colab."""
 if not OUT.is_dir():
  OUT.mkdir(parents=True,exist_ok=True)
 audit=power_quality_audit(OUT)
 (OUT/'PACKAGING_README.txt').write_text(
  'Task 3D results. Numerical values are *hypothetical activity scenarios*.\n'
  'Review Task3D_quality_audit.json and the original OpenSTA warnings.\n'
  'The results MUST NOT be described as measured workload power or achieved TOPS/W.\n'
  'Original mapped Verilog and Liberty inputs are archived under input/.\n',
  encoding='utf-8')
 dest=(Path('/content') if Path('/content').exists() else Path.cwd())/NAME
 with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
  for p in sorted(WORK.rglob('*')):
   if p.is_file():
    z.write(p,p.relative_to(WORK).as_posix())
 with zipfile.ZipFile(dest) as z:
  if z.testzip() is not None:
   raise RuntimeError('The result archive failed its ZIP CRC check')
  required=['results/status.json','results/Task3D_quality_audit.json']
  missing=[x for x in required if x not in z.namelist()]
  if missing:
   raise RuntimeError('Result ZIP is missing required files: '+', '.join(missing))
 print('Results ZIP:',dest,'bytes:',dest.stat().st_size,flush=True)
 print('Power quality:',audit['quality_decision'],flush=True)
 try:
  from google.colab import files
 except ImportError:
  print('Outside Colab: ZIP is saved on disk at',dest,flush=True)
 else:
  files.download(str(dest))

def main():
 if WORK.exists(): shutil.rmtree(WORK)
 OUT.mkdir(parents=True,exist_ok=True)
 ROOT.mkdir(parents=True,exist_ok=True)
 status={"stage":"3D","status":"STARTED","tool":"OpenSTA", "date_utc":datetime.now(timezone.utc).isoformat(),
 "power_method":"propagated hypothetical input activity, Liberty typical, ideal interconnect", 
 "power_measured_from_waveforms":False,"power_estimation_scenario_only":True,
 "vcd_or_saif_annotated":False,"physical_power_measured":False,"tops_w_measured":False,
 "clock_target_MHz":100,"clock_measured_MHz":None,
 "note":"Do not use scenario powers to claim achieved TOPS/W or silicon energy efficiency."}
 try:
  archive=get_uploaded_archive()
  status['input_archive_sha256']=sha256(archive.read_bytes())
  prev=read_and_verify(archive)
  for top in TOPS:
   assert prev[top]['input_netlist_sha256']==EXPECTED_3C_NETLIST_HASHES[top],f'Task3B netlist mismatch with Task3C validated source: {top}'
  make_sdc()
  download_liberty(EXPECTED_LIBRARY_SHA256)
  toolname, toolpath=ensure_tool()
  status['sta_executable']=toolpath
  rows=[]
  for top in TOPS:
   for activity in ACTIVITIES:
    tag,tcl=make_power_tcl(top,activity)
    rc,log=run([toolpath,'-exit',str(tcl)],f'{tag}.log',timeout=900)
    if rc!=0: raise RuntimeError(f'OpenSTA failed for {tag}; consult its log.')
    row=dict(top=top,activity_transitions_per_cycle=activity,scenario_label=f'{activity:.2f} hypothetical toggles/cycle',
             cell_area_um2=prev[top]['cell_area_um2'],mapped_cell_instances=prev[top]['mapped_cell_instances'],
             input_netlist_sha256=prev[top]['input_netlist_sha256'],clock_target_MHz=100)
    row.update(parse_power(log,tag))
    rows.append(row)
    print(tag, 'TOTAL',row['total_mW'],'mW (SCENARIO ESTIMATE ONLY)',flush=True)
  status['status']='PASS_ASSUMPTION_BASED_POWER_SCENARIOS'
  status['library_sha256']=EXPECTED_LIBRARY_SHA256
  status['scenarios']=rows
  status['power_quality']='SCENARIO_ONLY; CHECK Task3D_quality_audit.json FOR NONCONVERGENCE'
  fields=list(rows[0].keys())
  with (OUT/'Task3D_activity_scenarios.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=fields)
   w.writeheader();w.writerows(rows)
  (OUT/'status.json').write_text(json.dumps(status,indent=2))
  (OUT/'Task3D_limitations.txt').write_text('''TASK 3D — HYPOTHETICAL ACTIVITY-BASED POWER ESTIMATION (NOT MEASURED ENERGY)
- Two unchanged Task3B mapped Nangate45 typical-corner standard-cell netlists, each verified against Task3C hashes.
- 100 MHz clock is an illustrative target shown to meet Task3C ideal pre-layout setup constraints; not measured Fmax.
- Three hypothetical primary-input toggle scenarios (0.02, 0.10, 0.30 transitions/clock period). They are NOT actual gate-level signal activities.
- OpenSTA estimates internal+switching+leakage power from typical Liberty models and propagated assumed activity; no VCD or SAIF is annotated.
- No routed wire parasitics, physical placement, realistic clock-tree, actual workload toggle annotation, model-level inference, supply regulator or off-chip DRAM power.
- Results are sensitivity scenarios, NOT validated real activity-based power, observed energy per inference, or achieved TOPS/W.
- To make stronger power claims next, obtain gate-level simulation VCD/SAIF corresponding to mapped netlist and actual workloads, add parasitics and realistic memory/clock assumptions, and verify annotation completeness.
- Lecturer approval required for Yosys/OpenSTA instead of Design Compiler and Qwen3.5 instead of assignment's Qwen3.
''')
  try:
   import matplotlib
   matplotlib.use('Agg')
   import matplotlib.pyplot as plt
   fig,ax=plt.subplots(figsize=(7,4.5))
   for top in TOPS:
    sub=[r for r in rows if r['top']==top]
    ax.plot([x['activity_transitions_per_cycle'] for x in sub],[x['total_mW'] for x in sub],marker='o',label=('1 lane' if 'lane1' in top else '4 lanes'))
   ax.set(xlabel='Assumed primary-input transitions per clock cycle',ylabel='Estimated power (mW)',title='OpenSTA hypothetical activity scenarios (not measured)')
   ax.legend();ax.grid(alpha=.2)
   fig.tight_layout();fig.savefig(OUT/'Task3D_power_sensitivity.png',dpi=150);plt.close(fig)
  except Exception as e:
   (OUT/'plot_warning.txt').write_text(str(e))
  print('Task 3D assumption-based sensitivity scenarios generated (NOT measured power).')
 except Exception as e:
  status['status']='ERROR';status['error']=str(e)
  (OUT/'ERROR.txt').write_text(traceback.format_exc())
  (OUT/'status.json').write_text(json.dumps(status,indent=2))
  print('TASK 3D ERROR:',e,flush=True)
 finally:
  package_and_download()
 if status['status']!='PASS_ASSUMPTION_BASED_POWER_SCENARIOS':
  raise RuntimeError('Task 3D could not finish: examine ERROR.txt in downloaded ZIP')

if __name__=='__main__':
 main()

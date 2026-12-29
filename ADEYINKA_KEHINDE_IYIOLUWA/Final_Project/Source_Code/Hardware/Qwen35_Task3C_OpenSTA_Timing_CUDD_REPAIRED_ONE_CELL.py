#!/usr/bin/env python3
"""Task 3C — pre-layout STA for the unchanged Task 3B Nangate45 netlists.

CUDD-build repair v2: regenerates stale Autotools files in Git checkouts and
can fall back to the CUDD 3.0.0 release used by OpenSTA Ubuntu Docker builds.

Designed to be run as one Python file in Google Colab (CPU-only).
It asks for Task3B results, checks mapped files and library checksum,
builds official OpenSTA from source when necessary, runs an identical 100 MHz SDC on both lanes,
and ALWAYS downloads a ZIP with either verifiable timing reports or ERROR.txt.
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

NAME = "Qwen35_Task3C_OpenSTA_Timing_Results.zip"
WORK = Path("/content/Qwen35_Task3C_Work" if Path("/content").exists() else "./Qwen35_Task3C_Work").resolve()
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
 text = f"""# TASK 3C — illustrative, PRE-LAYOUT Nangate45 typical corner constraints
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
 (OUT / "Task3C_constraints.sdc").write_text(text, encoding="utf-8")
 return text


def make_tcl(top):
 # Capture full report on stdout. A catch ensures failures are never mistaken for a PASS.
 s = f"""# OpenSTA Task 3C / {top}; library and mapped netlist verified in Python
if {{[catch {{
    read_liberty {ROOT / LIBNAME}
    read_verilog {ROOT / (top + '_mapped.v')}
    link_design -no_black_boxes {top}
    read_sdc {OUT / 'Task3C_constraints.sdc'}
    puts "TASK3C_BEGIN_VALID_REPORT {top}"
    report_units
    check_setup
    puts "TASK3C_BEGIN_SETUP_PATHS {top}"
    report_checks -path_delay max -group_path_count 12
    puts "TASK3C_BEGIN_WNS {top}"
    report_wns -max
    puts "TASK3C_BEGIN_TNS {top}"
    report_tns -max
    puts "TASK3C_END_VALID_REPORT {top}"
}} errmsg options]}} {{
    puts stderr "TASK3C_STA_ERROR: $errmsg"
    exit 2
}}
"""
 (OUT / f"{top}.tcl").write_text(s, encoding="utf-8")
 return OUT / f"{top}.tcl"


FLOAT = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
def parse_timing(log, top):
 if f"TASK3C_END_VALID_REPORT {top}" not in log:
  raise RuntimeError(f"STA report missing successful completion marker: {top}")
 if re.search(r"(?im)^\s*(?:Error:|TASK3C_STA_ERROR:)", log):
  raise RuntimeError(f"STA reported errors for {top}; inspect {top}_sta.log")
 paths = re.findall(r"(?m)^\s*Startpoint\s*:\s*(.+)", log)
 endpoints = re.findall(r"(?m)^\s*Endpoint\s*:\s*(.+)", log)
 if not paths or not endpoints:
  raise RuntimeError(f"STA did not provide any constrained path for {top}; cannot report timing.")
 sect_wns=log.split(f"TASK3C_BEGIN_WNS {top}")[-1].split(f"TASK3C_BEGIN_TNS {top}")[0]
 sect_tns=log.split(f"TASK3C_BEGIN_TNS {top}")[-1].split(f"TASK3C_END_VALID_REPORT {top}")[0]
 def parse_number(s, key):
  m=re.search(r"(?im)^\s*"+key+r"(?:\s+(?:max|min))?\s*[:=]?\s*"+FLOAT+r"\s*$", s)
  return float(m.group(1)) if m else None
 wns=parse_number(sect_wns, "wns")
 tns=parse_number(sect_tns, "tns")
 slacks=[float(x) for x in re.findall(r"(?im)^\s*slack\s*(?:\([^)]+\))?\s*"+FLOAT, log)]
 if wns is None and slacks:
  wns=min(slacks)
 if wns is None or tns is None:
  raise RuntimeError(f"Failed to parse WNS/TNS from {top}; inspect full STA log.")
 if not (abs(wns)<1e8 and abs(tns)<1e12):
  raise RuntimeError("Invalid WNS or TNS values.")
 if slacks and wns < -1e-6 and abs(wns-min(slacks)) > 0.15:
  raise RuntimeError("Critical path slack does not agree with WNS.")
 return {"top":top,
  "clock_period_ns":CLOCK_PERIOD_NS,
  "wns_ns":wns,"tns_ns":tns,
  "critical_path_startpoint":paths[0],
  "critical_path_endpoint":endpoints[0],
  "reported_path_count":len(paths),
  "timing_met_at_100MHz_under_assumptions": bool(wns >= -1e-6),
  "clock_frequency_MHz_measured":None,
  "power_mW_measured":None,
  "TOPS_per_W_measured":None}


def save_report(rows, prev, status):
 for d in rows:
  d.update(prev[d["top"]])
 out_path=OUT / "Task3C_timing_summary.csv"
 cols=["top","mapped_cell_instances","cell_area_um2","clock_period_ns","wns_ns","tns_ns","reported_path_count","timing_met_at_100MHz_under_assumptions","critical_path_startpoint","critical_path_endpoint","input_netlist_sha256","clock_frequency_MHz_measured","power_mW_measured","TOPS_per_W_measured"]
 with out_path.open("w",newline="") as f:
  w=csv.DictWriter(f, fieldnames=cols)
  w.writeheader(); w.writerows(rows)
 status["designs"]=rows
 (OUT / "status.json").write_text(json.dumps(status, indent=2))
 try:
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  fig,ax=plt.subplots(figsize=(7,4.2))
  bars=ax.bar(["1 lane","4 lanes"],[r["wns_ns"] for r in rows])
  ax.axhline(0,linestyle="--",linewidth=1)
  ax.set_ylabel("Worst negative slack (ns)")
  ax.set_title("OpenSTA setup slack at illustrative 10 ns period")
  ax.grid(axis="y", alpha=.2)
  fig.tight_layout();fig.savefig(OUT / "Task3C_WNS_comparison.png",dpi=160);plt.close(fig)
 except Exception as e:
  (OUT/"plot_warning.txt").write_text(str(e))


def package_and_download():
 out = (Path("/content") if Path("/content").exists() else Path.cwd())/NAME
 with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
  for p in sorted(OUT.rglob("*")):
   if p.is_file(): z.write(p,p.relative_to(OUT))
 print("Results ZIP:",out,"bytes:",out.stat().st_size, flush=True)
 try:
  from google.colab import files
  files.download(str(out))
 except ImportError:
  print("Not in Colab: results saved to",out)
 return out


def main():
 if WORK.exists(): shutil.rmtree(WORK)
 OUT.mkdir(parents=True,exist_ok=True)
 ROOT.mkdir(parents=True,exist_ok=True)
 status={"stage":"3C","status":"STARTED","tool":"OpenSTA", "date_utc":datetime.now(timezone.utc).isoformat(),
   "clock_constraint_MHz":100,"pre_layout":True,"ideal_interconnect":True,
   "no_clock_tree_or_spef":True,"full_qwen_inference_implemented":False,
   "latency_measured_in_time":False,"power_measured":False,"tops_w_measured":False,
   "synthesis_source":SOURCE_NOTE,
   "methodology_note":"WNS/TNS at illustrative fixed 10ns clock under simple I/O constraints; not validated Fmax, signoff or physical timing."}
 try:
  archive=get_uploaded_archive()
  status["input_archive_sha256"]=sha256(archive.read_bytes())
  prev=read_and_verify(archive)
  make_sdc()
  download_liberty(EXPECTED_LIBRARY_SHA256)
  toolname, toolpath=ensure_tool()
  status["sta_executable"]=toolpath
  rows=[]
  for top in TOPS:
   tcl=make_tcl(top)
   if toolname=="openroad": cmd=[toolpath,"-exit",str(tcl)]
   else: cmd=[toolpath,"-exit",str(tcl)]
   rc, log=run(cmd, f"{top}_sta.log", timeout=900)
   if rc: raise RuntimeError(f"OpenSTA returned {rc} for {top}. See {top}_sta.log.")
   metrics=parse_timing(log,top)
   print(top,"WNS (ns):",metrics["wns_ns"],"TNS (ns):",metrics["tns_ns"],flush=True)
   rows.append(metrics)
  status["status"]="PASS_PRELAYOUT_TIMING_REPORTS"
  status["library_sha256"]=EXPECTED_LIBRARY_SHA256
  save_report(rows,prev,status)
  (OUT/"README_LIMITATIONS.txt").write_text(
   "TASK 3C — STATIC TIMING REPORTS FOR PRE-LAYOUT NANGATE45 TYPICAL LIBRARY\n"
   "1. Input designs are the unchanged two technology-mapped netlists from successful Task3B.\n"
   "2. Constraints: 10ns / 100MHz target, 1ns max input delay and output delay, 0.1ns uncertainty, ideal interconnect and ideal clock.\n"
   "3. No routed parasitics, CTS, PVT multi-corner analysis, physical signoff or re-synthesis to close timing.\n"
   "4. Negative WNS means that the target is not met under these illustrative assumptions. Positive WNS is not demonstrated silicon Fmax.\n"
   "5. Fmax and minimum feasible period are NOT reported as measured results, because critical I/O timing, parasitics and other constraints matter.\n"
   "6. Power and TOPS/W are NOT measured. No complete Qwen inference.\n"
   "7. Yosys/OpenSTA and Qwen3.5 substitution still need instructor approval.\n")
  print("TASK 3C: PRE-LAYOUT TIMING REPORTS GENERATED (not signoff).",flush=True)
 except Exception as e:
  status["status"]="ERROR"
  status["error"]=str(e)
  (OUT / "ERROR.txt").write_text(traceback.format_exc())
  (OUT / "status.json").write_text(json.dumps(status,indent=2))
  print("TASK 3C ERROR:",e,flush=True)
 finally:
  package_and_download()
 if status["status"]!="PASS_PRELAYOUT_TIMING_REPORTS":
  raise RuntimeError("Task 3C did not complete; open ERROR.txt in downloaded results ZIP.")

if __name__ == "__main__":
 main()

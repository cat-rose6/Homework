#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${LIB:?Set LIB to absolute path of sky130_fd_sc_hd__tt_025C_1v80.lib}"
mkdir -p build
for mode in 1 0; do
 for lanes in 4 8 16; do
  tag=L${lanes}_B${mode}
  export NET="build/$tag.v"
  yosys -Q -p "read_verilog ../task2/core.v; chparam -set LANES $lanes -set OVERLAP $mode engine; synth -top engine -noabc; dfflibmap -liberty $LIB; abc -fast -liberty $LIB; clean; stat -liberty $LIB; write_verilog -noattr -noexpr $NET" > "build/$tag.log"
  grep 'Chip area' "build/$tag.log" > "$tag.rpt"
  sta -no_init -exit timing.tcl > "build/$tag.sta" 2>&1
  cat "build/$tag.sta" >> "$tag.rpt"
  grep -E 'slack|Total |Error:|Chip area' "$tag.rpt"
 done
done

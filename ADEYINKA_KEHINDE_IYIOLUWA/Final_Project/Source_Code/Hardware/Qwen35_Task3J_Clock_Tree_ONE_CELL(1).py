"""Task 3J: standalone clock-tree demonstration, not PDN/routing/signoff.
Reuse exact Task 3H-R3 placement and Task 3I 50 ns constraints.
"""
from pathlib import Path
import hashlib, json, zipfile, shutil, subprocess, re, urllib.request, tempfile
ROOT=Path('/content') if Path('/content').is_dir() else Path.cwd()
OUT=Path(tempfile.mkdtemp(prefix='Qwen35_Task3J_',dir=ROOT))
RESULT=ROOT/'Qwen35_Task3J_Clock_Tree_Results.zip'
LIBNAME='sky130_fd_sc_hd__tt_025C_1v80.lib'
LIBSHA='ec0e1067a35c8bf20b11e58d1e8ac53326067e4dac84a125cc1b917a3518d0d9'
NETSHA='2d1e0d1510f50a7d606c17b6840aee41529b0cfc8a65aa7653cfe11eca21fed7'
ODBSHA='f2d4db1f3f62562f425f5036d2873c0da4ffd60769b383a03be4fa10f32b0210'
ZIPSHA='1a8b1aa3caaeb642b8458d1ea8972f446222ef3e6cf154e10a4318b55ec08d0a'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
state={'status':'INCOMPLETE','period_ns':50,'frequency_mhz':20,'scope':'standalone CTS demonstration; no PDN, tapcell, routing, extracted parasitics, or signoff; inherited max-only I/O constraints','timing_met':None}
def parse(log,stage):
 result={}
 for typ,kind in [('SETUP','max'),('HOLD','min')]:
  start=f'TASK3J_{stage}_{typ}_BEGIN'; end=f'TASK3J_{stage}_{typ}_END'
  if log.count(start)!=1 or log.count(end)!=1: raise RuntimeError('Missing timing section '+start)
  section=log.split(start)[1].split(end)[0]
  for name,label in [('worst_slack_ns','worst slack'),('tns_ns','tns')]:
   matches=re.findall(r'^\s*'+label+r'\s+(?:'+kind+r'\s+)?([-+]?\d+(?:\.\d+)?)\s*$',section,re.M|re.I)
   if len(matches)!=1: raise RuntimeError('Missing/ambiguous '+start+' '+label)
   result[typ.lower()+'_'+name]=float(matches[0])
 return result

def timing(stage):
 lines=[]
 for typ,kind in [('SETUP','max'),('HOLD','min')]:
  lines += [f'puts "TASK3J_{stage}_{typ}_BEGIN"',f'report_worst_slack -{kind} -digits 3',f'report_tns -{kind} -digits 3',f'report_checks -path_delay {kind} -group_path_count 2',f'puts "TASK3J_{stage}_{typ}_END"']
 return lines
try:
 candidates=list(ROOT.glob('Qwen35_Task3H_R3_SKY130_Placement_Results*.zip'))
 src=next((p for p in candidates if sha(p)==ZIPSHA),None)
 if src is None: raise RuntimeError('Upload the exact successful Task 3H-R3 results ZIP (2) to /content. No rerun of 3G/3H needed.')
 with zipfile.ZipFile(src) as z:
  if z.testzip() is not None: raise RuntimeError('Corrupt input ZIP')
  st=json.loads(z.read('results/status.json'))
  assert st['status']=='PASS_SKY130_ONE_LANE_PRE_ROUTE_PLACEMENT' and st['placed_instances']==15521
  assert st['liberty_sha256']==LIBSHA and st['mapped_netlist_sha256']==NETSHA
  assert hashlib.sha256(z.read('source/task3a_lane1_top_sky130_mapped.v')).hexdigest()==NETSHA
  odb=OUT/'baseline.odb'; odb.write_bytes(z.read('results/task3h_lane1_placed.odb')); assert sha(odb)==ODBSHA
  original=z.read('results/task3h_exact_gate_place.tcl').decode()
 state.update(input_zip_sha256=sha(src),baseline_odb_sha256=sha(odb),mapped_netlist_sha256=NETSHA)
 exe=shutil.which('openroad')
 if not exe: raise RuntimeError('OpenROAD missing. Restore your successful Ubuntu 24.04 DEB installation in this Colab runtime.')
 version=subprocess.check_output([exe,'-version'],text=True).strip(); assert version==st['openroad_version'].strip(); state['openroad_version']=version
 lib=ROOT/'Qwen35_Task3H_R3_SKY130_Work'/'source'/LIBNAME
 if not lib.exists():
  lib=ROOT/'Qwen35_Task3I_Timing_Work'/LIBNAME
 if not lib.exists():
  lib=OUT/LIBNAME
  url='https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/'+st['orfs_platform_commit']+'/flow/platforms/sky130hd/lib/'+LIBNAME
  urllib.request.urlretrieve(url,lib)
 assert sha(lib)==LIBSHA; state['liberty_sha256']=sha(lib)
 constraints=[l for l in original.splitlines() if l.startswith(('set_false_path ','set_input_delay ','set_output_delay ','set_wire_rc '))]; assert len(constraints)==5
 # Ordinary single-domain SKY130HD clock buffers. Validate their masters in the loaded database.
 lines=[f'read_db {{{odb}}}',f'read_liberty {{{lib}}}','set b [ord::get_db_block]','set db [ord::get_db]','set original_cells [dict create]','foreach i [$b getInsts] {dict set original_cells [$i getName] [[$i getMaster] getName]}','puts "TASK3J_PRE_COUNT [dict size $original_cells]"','if {[dict size $original_cells] != 15521} {error "Baseline instance mismatch"}','create_clock -name core_clock -period 50 [get_ports clk]',*constraints,'check_placement -verbose','estimate_parasitics -placement',*timing('PRE'),
 'set buffers {sky130_fd_sc_hd__clkbuf_4 sky130_fd_sc_hd__clkbuf_8}',
 'foreach cell $buffers {if {[$db findMaster $cell] == "NULL"} {error "Missing CTS buffer master $cell"}}',
 'clock_tree_synthesis -root_buf sky130_fd_sc_hd__clkbuf_8 -buf_list $buffers -sink_clustering_enable',
 'report_cts','puts "TASK3J_CTS_COMPLETE"','detailed_placement','check_placement -verbose','puts "TASK3J_LEGALIZED"',
 'set remaining 0','set changed 0','set added 0','set fh [open {'+str(OUT/'inserted_cells.tsv')+'} w]','puts $fh "instance\tmaster"',
 'foreach i [$b getInsts] {set n [$i getName]; set m [[$i getMaster] getName]; if {[dict exists $original_cells $n]} {incr remaining; if {[dict get $original_cells $n] ne $m} {incr changed}} else {incr added; puts $fh "$n\t$m"}}','close $fh','puts "TASK3J_RETAINED $remaining"','puts "TASK3J_CHANGED_MASTERS $changed"','puts "TASK3J_ADDED $added"','puts "TASK3J_POST_COUNT [llength [$b getInsts]]"',
 'if {$remaining != 15521 || $changed != 0 || $added <= 0} {error "Unexpected CTS instance changes"}',
 'set_propagated_clock [all_clocks]','estimate_parasitics -placement',*timing('POST'),
 'if {[catch {report_clock_skew} skewerr]} {puts "TASK3J_SKEW_REPORT_UNAVAILABLE $skewerr"}',
 'if {[catch {report_clock_latency} laterr]} {puts "TASK3J_LATENCY_REPORT_UNAVAILABLE $laterr"}',
 f'write_def {{{OUT/"post_cts.def"}}}',f'write_db {{{OUT/"post_cts.odb"}}}',f'write_verilog {{{OUT/"post_cts.v"}}}',f'write_sdc {{{OUT/"post_cts.sdc"}}}','puts "TASK3J_DONE"']
 tcl=OUT/'task3j.tcl'; tcl.write_text('\n'.join(lines)+'\n')
 print('Running CTS with exact baseline at 50 ns. Logs:',OUT,flush=True)
 logpath=OUT/'openroad.log'
 with logpath.open('w') as f:
  proc=subprocess.run([exe,'-exit',str(tcl)],stdout=f,stderr=subprocess.STDOUT,timeout=1800)
 log=logpath.read_text(errors='replace'); print(log[-5000:],flush=True); state['returncode']=proc.returncode
 if proc.returncode or re.search(r'\[ERROR\]|^Error:',log,re.M): raise RuntimeError('OpenROAD error; inspect openroad.log')
 for marker in ('TASK3J_CTS_COMPLETE','TASK3J_LEGALIZED','TASK3J_DONE'): assert marker in log
 for label in ('PRE_COUNT','RETAINED','CHANGED_MASTERS','ADDED','POST_COUNT'):
  m=re.search(r'^TASK3J_'+label+r' (\d+)$',log,re.M); assert m; state[label.lower()]=int(m[1])
 assert state['retained']==15521 and state['changed_masters']==0 and state['added']>0 and state['post_count']==15521+state['added']
 pre=parse(log,'PRE'); post=parse(log,'POST'); state.update(pre_cts_timing=pre,post_cts_timing=post)
 assert abs(pre['setup_worst_slack_ns']-8.578)<=0.05 and abs(pre['hold_worst_slack_ns']-0.435)<=0.05 and abs(pre['setup_tns_ns'])<=0.01 and abs(pre['hold_tns_ns'])<=0.01,'Baseline timing reproduction failed'
 for name in ('post_cts.def','post_cts.odb','post_cts.v','post_cts.sdc','inserted_cells.tsv'):
  assert (OUT/name).stat().st_size>0
 state['timing_met']=all(v>=-0.0005 for v in post.values()); state['post_cts_odb_sha256']=sha(OUT/'post_cts.odb'); state['status']='CTS_DEMONSTRATION_COMPLETED_TIMING_MET' if state['timing_met'] else 'CTS_DEMONSTRATION_COMPLETED_TIMING_VIOLATION'
except Exception as exc:
 state['error']=repr(exc); print('INCOMPLETE:',repr(exc),flush=True)
finally:
 (OUT/'status.json').write_text(json.dumps(state,indent=2))
 with zipfile.ZipFile(RESULT,'w',zipfile.ZIP_DEFLATED) as z:
  for p in OUT.iterdir():
   if p.is_file() and p.name not in ('baseline.odb',LIBNAME): z.write(p,p.name)
 print(json.dumps(state,indent=2)); print('Saved:',RESULT)
 try:
  from google.colab import files
  files.download(str(RESULT))
 except ImportError: pass

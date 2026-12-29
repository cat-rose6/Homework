"""Task 3I: fixed-placement, typical-corner, pre-CTS timing sweep in Colab."""
from pathlib import Path
import hashlib, zipfile, json, csv, re, shutil, subprocess, urllib.request, os

ROOT=Path('/content') if Path('/content').is_dir() else Path.cwd()
OUT=ROOT/'Qwen35_Task3I_Timing_Work'; OUT.mkdir(exist_ok=True)
RESULT=ROOT/'Qwen35_Task3I_PreCTS_Timing_Results.zip'
LIBSHA='ec0e1067a35c8bf20b11e58d1e8ac53326067e4dac84a125cc1b917a3518d0d9'
NETSHA='2d1e0d1510f50a7d606c17b6840aee41529b0cfc8a65aa7653cfe11eca21fed7'
LIBNAME='sky130_fd_sc_hd__tt_025C_1v80.lib'
PERIODS=[40,42,45,50,60]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
state={'status':'INCOMPLETE','scope':'Fixed placement, ideal clock, typical corner, no routing or CTS','periods_ns':PERIODS}
rows=[]
try:
    candidates=sorted(ROOT.glob('Qwen35_Task3H_R3_SKY130_Placement_Results*.zip'),key=lambda p:p.stat().st_mtime,reverse=True)
    if not candidates: raise RuntimeError('Upload your successful Task 3H-R3 results ZIP through Colab Files panel.')
    with zipfile.ZipFile(candidates[0]) as z:
        assert z.testzip() is None
        st=json.loads(z.read('results/status.json'))
        assert st['status']=='PASS_SKY130_ONE_LANE_PRE_ROUTE_PLACEMENT'
        assert st['placed_instances']==15521 and st['mapped_netlist_sha256']==NETSHA and st['liberty_sha256']==LIBSHA
        assert hashlib.sha256(z.read('source/task3a_lane1_top_sky130_mapped.v')).hexdigest()==NETSHA
        odb=OUT/'baseline.odb'; odb.write_bytes(z.read('results/task3h_lane1_placed.odb'))
        original=z.read('results/task3h_exact_gate_place.tcl').decode()
    state['input_zip_sha256']=sha(candidates[0]); state['odb_sha256']=sha(odb)
    exe=shutil.which('openroad')
    if not exe: raise RuntimeError('OpenROAD missing. Use the same Colab runtime or install the previously successful Ubuntu 24.04 DEB first.')
    version=subprocess.check_output([exe,'-version'],text=True).strip(); state['openroad_version']=version
    if st['openroad_version'].strip()!=version: raise RuntimeError('OpenROAD version differs from Task 3H-R3; restore original binary for reproducibility.')
    lib=ROOT/'Qwen35_Task3H_R3_SKY130_Work'/'source'/LIBNAME
    if not lib.exists():
        lib=OUT/LIBNAME
        if not lib.exists():
            url='https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/'+st['orfs_platform_commit']+'/flow/platforms/sky130hd/lib/'+LIBNAME
            urllib.request.urlretrieve(url,lib)
    if sha(lib)!=LIBSHA: raise RuntimeError('Liberty checksum mismatch; restore exact Task 3G library.')
    state['liberty_sha256']=sha(lib)
    constraints=[l for l in original.splitlines() if l.startswith(('set_false_path ','set_input_delay ','set_output_delay ','set_wire_rc '))]
    assert len(constraints)==5
    for p in PERIODS:
        tcl=OUT/f'period_{p}.tcl'; log=OUT/f'period_{p}.log'
        lines=[f'read_db {{{odb}}}',f'read_liberty {{{lib}}}', 'set b [ord::get_db_block]', 'puts "TASK3I_INSTANCES [llength [$b getInsts]]"', f'create_clock -name core_clock -period {p} [get_ports clk]',*constraints,'check_placement -verbose','estimate_parasitics -placement','puts "TASK3I_SETUP_BEGIN"','report_worst_slack -max -digits 3','report_tns -max -digits 3','report_checks -path_delay max -group_path_count 2','puts "TASK3I_SETUP_END"','puts "TASK3I_HOLD_BEGIN"','report_worst_slack -min -digits 3','report_tns -min -digits 3','report_checks -path_delay min -group_path_count 2','puts "TASK3I_HOLD_END"','puts "TASK3I_DONE"']
        tcl.write_text('\n'.join(lines)+'\n')
        proc=subprocess.run([exe,'-exit',str(tcl)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=600)
        log.write_text(proc.stdout)
        row={'period_ns':p,'frequency_mhz':1000/p,'setup_worst_slack_ns':'','setup_tns_ns':'','hold_worst_slack_ns':'','hold_tns_ns':'','status':'INCOMPLETE'}
        if proc.returncode==0 and 'TASK3I_DONE' in proc.stdout and 'TASK3I_INSTANCES 15521' in proc.stdout and not re.search(r'\[ERROR\]|^Error:',proc.stdout,re.M):
            for mode in ('setup','hold'):
                section=proc.stdout.split('TASK3I_'+mode.upper()+'_BEGIN')[1].split('TASK3I_'+mode.upper()+'_END')[0]
                for key,pat in [('worst_slack_ns',r'worst\s+slack\s+([-+]?\d+(?:\.\d+)?)'),('tns_ns',r'\btns\s+([-+]?\d+(?:\.\d+)?)')]:
                    m=re.search(pat,section,re.I)
                    if m: row[mode+'_'+key]=float(m.group(1))
            if all(row[k]!='' for k in ('setup_worst_slack_ns','setup_tns_ns','hold_worst_slack_ns','hold_tns_ns')):
                row['status']='MEASURED'
        rows.append(row); print(row,flush=True)
    state['status']='PASS_TIMING_SWEEP_COMPLETED' if all(r['status']=='MEASURED' for r in rows) and len(rows)==len(PERIODS) else 'INCOMPLETE_TIMING_SWEEP'
    if rows and rows[0]['status']=='MEASURED': state['baseline_40ns_slack_matches_R3_within_0p05ns']=abs(rows[0]['setup_worst_slack_ns']+1.42)<=0.05
except Exception as exc:
    state['error']=repr(exc); print(state['error'])
finally:
    (OUT/'status.json').write_text(json.dumps(state,indent=2))
    fields=['period_ns','frequency_mhz','setup_worst_slack_ns','setup_tns_ns','hold_worst_slack_ns','hold_tns_ns','status']
    with (OUT/'timing_sweep.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    with zipfile.ZipFile(RESULT,'w',zipfile.ZIP_DEFLATED) as z:
        for p in OUT.iterdir():
            if p.suffix in ('.tcl','.log','.csv','.json'): z.write(p,p.name)
    print('Saved:',RESULT)
    try:
        from google.colab import files
        files.download(str(RESULT))
    except ImportError: pass

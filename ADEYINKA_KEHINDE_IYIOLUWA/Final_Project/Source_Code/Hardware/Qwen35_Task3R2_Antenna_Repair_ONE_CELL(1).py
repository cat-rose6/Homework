"""Task 3R2: one bounded second antenna-repair attempt on a COPY of the R1 repaired checkpoint.
Re-extract and re-evaluate timing/power only after route and connectivity checks.
Not foundry DRC/LVS, GDS, or signoff. Run in the existing Colab CPU runtime.
"""
from pathlib import Path
import hashlib, json, zipfile, re, subprocess, shutil, tempfile, urllib.request, math, time
ROOT=Path('/content')
OUT=Path(tempfile.mkdtemp(prefix='Qwen35_Task3R2_',dir=ROOT))
RESULT=ROOT/'Qwen35_Task3R2_Antenna_Repair_Results.zip'
SOURCE_SHA='711a73a2adc94a7213014cbcf4bccb788653e90f2cc7a4dff89a8947c4cf68c6'
LIBNAME='sky130_fd_sc_hd__tt_025C_1v80.lib'
LIBSHA='ec0e1067a35c8bf20b11e58d1e8ac53326067e4dac84a125cc1b917a3518d0d9'
BASE='https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/5878d792775ec5496f06037b675a3914dc8702a9/flow/platforms/sky130hd/'
EXPECTED={'post_drt.odb':'9e5f75eae41777023eeab8a102fddc6800298849a518c45529030feefbfc5c9c','post_drt.sdc':'8762ce70e24c7792d41f9caec6a9c2f13c6fc94a2393737d34b1649b67e41762','rcx_patterns.rules':'d5bd9b1077ceac9929416abca272a6d52e51cd9a575453a31d129817bb286476','multiterminal_signal_nets.txt':'299bdf48e86a4061c2f98615a580a464048137ba0e30fb368ea403077e453fa0'}
R1_SHA='9f32bf4bb5cf6bc9ac79df0eee6b8d807d8cba59d9952b25b71824be517095fd'
R1_EXPECTED={'repaired.odb':'55aa4c8f54c9665e35107977a585e6a0e3f74a48cc45d7dc231a7155d460b64f','repaired.sdc':'229328f8e832522d6196efcfdb9ff339dc26ca0da597cd780165e310c29af343','repaired_required_nets.txt':'299bdf48e86a4061c2f98615a580a464048137ba0e30fb368ea403077e453fa0'}
state={'stage':'3R2','status':'INCOMPLETE','period_ns':60,'baseline_antenna_nets':4,'baseline_antenna_pins':4,'baseline_setup_ns':5.428,'baseline_hold_ns':0.458,'baseline_vectorless_power_w':0.00739,'scope':'Second bounded repair attempt on separate R1 checkpoint, ratio margin 20; typical-corner extracted STA, vectorless power; not signoff.'}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def checkpoint():
    (OUT/'status.json').write_text(json.dumps(state,indent=2))
    tmp=RESULT.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in OUT.iterdir():
            if p.is_file() and p.name not in (*EXPECTED,LIBNAME,'r1_input.odb','r1_input.sdc','r1_required_nets.txt'): z.write(p,p.name)
    tmp.replace(RESULT)
    print('Checkpoint:',RESULT,flush=True)
def run(exe,name,tcl,timeout):
    p=OUT/(name+'.tcl'); p.write_text(tcl)
    log=OUT/(name+'.log')
    print('Running',name,'log:',log,flush=True)
    with log.open('w') as f:
        proc=subprocess.Popen([exe,'-exit',str(p)],cwd=OUT,stdout=f,stderr=subprocess.STDOUT)
        start=time.monotonic()
        try:
            while proc.poll() is None:
                if time.monotonic()-start>timeout: raise TimeoutError(name+' timeout')
                try: proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    with log.open('rb') as r:
                        r.seek(max(0,log.stat().st_size-2000)); tail=r.read().decode(errors='replace').splitlines()
                    print(tail[-1] if tail else 'Running...',flush=True)
        finally:
            if proc.poll() is None:
                proc.kill(); proc.wait()
    t=log.read_text(errors='replace'); print(t[-4000:],flush=True)
    require(proc.returncode==0 and 'EXPERIMENT_DONE' in t and not re.search(r'\[ERROR(?:\s|\])|^Error:',t,re.M),name+' failed; inspect log')
    return t
def change_period(s,period):
    s2,n=re.subn(r'(?m)^(create_clock -name core_clock -period )50\.0000( \[get_ports \{clk\}\])$',lambda m:m[1]+f'{period:.4f}'+m[2],s)
    require(n==1,'Unexpected SDC clock definition'); return s2
def parse_sta(t):
    out={}
    for kind,mode in [('max','setup'),('min','hold')]:
        for label,key in [('worst slack','worst_slack_ns'),('tns','tns_ns')]:
            m=re.findall(r'^\s*'+label+r'\s+'+kind+r'\s+([-+]?\d+(?:\.\d+)?)\s*$',t,re.M|re.I)
            require(len(m)==1,'Missing '+mode+' '+label); out[mode+'_'+key]=float(m[0])
    return out
def parse_power(t):
    # OpenSTA report_power prints a Total row with four values in watts and a percentage.
    require(re.search(r'Power\s*\(Watts\)|Power\s*\(W\)|Power\s+\(Watts\)',t,re.I),'Power units not verified; inspect report')
    num=r'([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)'
    m=re.findall(r'^\s*Total\s+'+r'\s+'.join([num]*4)+r'(?:\s+\d+(?:\.\d+)?\s*%)?\s*$',t,re.M)
    require(len(m)==1,'Power Total row not recognized; inspect raw log')
    vals=list(map(float,m[0])); require(all(math.isfinite(v) and v>=0 for v in vals),'Invalid power value')
    require(math.isclose(sum(vals[:3]),vals[3],rel_tol=.02,abs_tol=1e-12),'Power components inconsistent')
    return dict(zip(['internal_w','switching_w','leakage_w','total_w'],vals))
def spef_audit(path,required):
    # Resolve SPEF NAME_MAP references, and remove SPEF escape characters
    # for comparison with the names exported directly from the baseline ODB.
    import math
    def norm(n): return n.replace('\\','')
    mapping={}; caps={}; current=None; in_map=False; res_count=0; cap_count=0; mode=None; ends=0
    for raw in path.open(encoding='utf-8',errors='strict'):
        f=raw.split()
        if not f: continue
        key=f[0]
        if key=='*NAME_MAP': in_map=True; continue
        if in_map and re.fullmatch(r'\*\d+',key) and len(f)>=2:
            mapping[key]=f[1]; continue
        if key.startswith('*') and not re.fullmatch(r'\*\d+',key): in_map=False
        if key=='*D_NET':
            require(len(f)>=3 and current is None,'Invalid/truncated D_NET')
            current=norm(mapping.get(f[1],f[1])); value=float(f[2]); mode=None
            require(current not in caps and math.isfinite(value) and value>=0,'Invalid or duplicate net capacitance')
            caps[current]=value
        elif key in ('*CAP','*RES','*CONN'): mode=key
        elif key=='*END':
            require(current is not None,'Unexpected SPEF END'); ends+=1; current=None; mode=None
        elif current is not None and key.isdigit() and mode in ('*CAP','*RES'):
            v=float(f[-1]); require(math.isfinite(v),'Nonfinite extracted RC value')
            if mode=='*RES':
                require(v>=0,'Negative extracted resistance'); res_count+=1
            else: cap_count+=1
    require(current is None and ends==len(caps) and caps and res_count>0 and cap_count>0,'Missing/truncated SPEF RC sections')
    req={norm(n) for n in required}; missing=sorted(req-set(caps))
    (OUT/'missing_spef_nets.txt').write_text('\n'.join(missing))
    return dict(spef_nets=len(caps),required_nets=len(req),required_nets_covered=len(req)-len(missing),missing_required_nets=len(missing),resistance_records=res_count,capacitance_records=cap_count,positive_total_capacitance_nets=sum(v>0 for v in caps.values()))


REPAIR_TCL='proc netname {term} {\n    set n [$term getNet]\n    if {$n eq "NULL"} {return "__UNCONNECTED__"}\n    return [$n getName]\n}\nproc snapshot {b} {\n    set result [dict create]\n    foreach i [$b getInsts] {\n        set name [$i getName]\n        dict set result [list INST $name] [[$i getMaster] getName]\n        foreach t [$i getITerms] {\n            dict set result [list ITERM $name [[$t getMTerm] getName]] [netname $t]\n        }\n    }\n    foreach t [$b getBTerms] {dict set result [list BTERM [$t getName]] [netname $t]}\n    return $result\n}\n\nset_routing_layers -signal met1-met5 -clock met3-met5\nset b [ord::get_db_block]\nset old [snapshot $b]\nif {[llength [$b getInsts]] != 25558} {error "Wrong R1 database"}\nputs "R_INPUT_RECORDS [dict size $old]"\nputs "BASELINE_ANTENNA_BEGIN"\ncheck_antennas -report_file baseline_antenna.rpt\nputs "BASELINE_ANTENNA_END"\n# Same post-DRT sequence as pinned ORFS detail_route.tcl.\nset changed [repair_antennas -ratio_margin 20]\nputs "REPAIR_RETURN $changed"\nif {!$changed} {\n    puts "NO_REPAIR_RETURNED"\n    puts EXPERIMENT_DONE\n    exit\n}\n# Supply patterns inherited from the verified PDN platform.\nforeach p {^VDD$ ^VDDPE$ ^VDDCE$ VPWR VPB} {add_global_connection -net VDD -inst_pattern {.*} -pin_pattern $p}\nforeach p {^VSS$ ^VSSE$ VGND VNB} {add_global_connection -net VSS -inst_pattern {.*} -pin_pattern $p}\nglobal_connect\ncheck_placement -verbose\ndetailed_route -output_drc repaired_drc.rpt -verbose 1\nwrite_db repaired.odb\nwrite_def repaired.def\nwrite_sdc repaired.sdc\nputs "R_DRVS [detailed_route_num_drvs]"\nputs "R_ROUTED [expr {[design_is_routed -verbose] ? 1 : 0}]"\nset b [ord::get_db_block]\nset new [snapshot $b]\ndict for {key value} $old {\n    if {![dict exists $new $key] || [dict get $new $key] ne $value} {error "Changed original connectivity: $key"}\n}\nputs "R_ORIGINAL_RECORDS [dict size $old]"\nset added 0\nset bad 0\nforeach i [$b getInsts] {\n    if {![dict exists $old [list INST [$i getName]]]} {\n        incr added\n        set master [[$i getMaster] getName]\n        if {![string match sky130_fd_sc_hd__diode_* $master]} {error "Unexpected new cell $master"}\n        foreach t [$i getITerms] {\n            set m [$t getMTerm]; set pn [$m getName]; set expected ""\n            if {[$m getSigType] eq "POWER" || $pn in {VDD VDDPE VDDCE VPWR VPB}} {set expected VDD}\n            if {[$m getSigType] eq "GROUND" || $pn in {VSS VSSE VGND VNB}} {set expected VSS}\n            if {$expected ne "" && [netname $t] ne $expected} {incr bad}\n        }\n    }\n}\nputs "R_ADDED_DIODES $added"\nputs "R_BAD_SUPPLY $bad"\nset total 0\nset missing 0\nset f [open repaired_required_nets.txt w]\nforeach n [$b getNets] {\n    if {[$n getSigType] in {POWER GROUND}} {continue}\n    if {[llength [$n getITerms]]+[llength [$n getBTerms]] < 2} {continue}\n    incr total\n    puts $f [$n getName]\n    if {[$n getWire] eq "NULL"} {incr missing}\n}\nclose $f\nputs "R_REQUIRED $total"\nputs "R_MISSING $missing"\ncheck_placement -verbose\nforeach name {VDD VSS} {\n    puts "GRID_${name}_BEGIN"\n    check_power_grid -net $name -error_file "repaired_grid_${name}_errors.rpt"\n    puts "GRID_${name}_END"\n}\nputs "FINAL_ANTENNA_BEGIN"\ncheck_antennas -report_file repaired_antenna.rpt\nputs "FINAL_ANTENNA_END"\nputs EXPERIMENT_DONE\n'

def antenna(log,label):
    t=log.split(label+'_BEGIN')[1].split(label+'_END')[0]
    return {k:int(re.findall(r'Found (\d+) '+k+r' violations',t)[-1]) for k in ('net','pin')}
def metric(log,key):
    m=re.findall(r'^R_'+key+r' (\d+)\s*$',log,re.M)
    require(len(m)==1,'Missing '+key); return int(m[0])
if __name__=='__main__':
    try:
        src=next((p for p in ROOT.glob('Qwen35_Task3OP_R2_Extracted_Timing_Results*.zip') if sha(p)==SOURCE_SHA),None)
        require(src is not None,'Upload exact Task3OP R2 results ZIP via Files panel')
        with zipfile.ZipFile(src) as z:
            require(z.testzip() is None,'ZIP CRC failure')
            prev=json.loads(z.read('status.json'))
            require(prev['stages']['3O']=='EXTRACTION_COMPLETE' and prev['spef_audit']['required_nets_covered']==16016,'Invalid baseline')
            for n in EXPECTED: (OUT/n).write_bytes(z.read(n))
        for n,h in EXPECTED.items(): require(sha(OUT/n)==h,'Checksum mismatch '+n)
        state['rules_source_sha256']=SOURCE_SHA
        r1=next((p for p in ROOT.glob('Qwen35_Task3R1_Antenna_Repair_Results*.zip') if sha(p)==R1_SHA),None)
        require(r1 is not None,'Upload exact Task3R1 antenna repair results ZIP via Files panel')
        with zipfile.ZipFile(r1) as z:
            require(z.testzip() is None,'R1 ZIP CRC failure')
            prev1=json.loads(z.read('status.json'))
            require(prev1['status']=='REPAIR_EVALUATED_NOT_SIGNOFF' and prev1['antenna_after']=={'net':4,'pin':4} and prev1['timing_met'] and prev1['routing']['drvs']==0 and prev1['routing']['missing']==0,'R1 checkpoint invalid')
            for n,dest in [('repaired.odb','r1_input.odb'),('repaired.sdc','r1_input.sdc'),('repaired_required_nets.txt','r1_required_nets.txt')]:
                (OUT/dest).write_bytes(z.read(n))
                require(sha(OUT/dest)==R1_EXPECTED[n],'R1 internal checksum mismatch '+n)
        state['source_sha256']=R1_SHA
        exe=shutil.which('openroad'); require(exe,'OpenROAD missing; reuse existing runtime')
        ver=subprocess.check_output([exe,'-version'],text=True).strip(); require(ver==prev['openroad_version'],'OpenROAD version changed'); state['openroad_version']=ver
        lib=next((p for p in [ROOT/'Qwen35_Task3H_R3_SKY130_Work'/'source'/LIBNAME,ROOT/'Qwen35_Task3I_Timing_Work'/LIBNAME] if p.is_file() and sha(p)==LIBSHA),None)
        if lib is None:
            lib=OUT/LIBNAME
            with urllib.request.urlopen(BASE+'lib/'+LIBNAME,timeout=120) as r: lib.write_bytes(r.read())
        require(sha(lib)==LIBSHA,'Liberty checksum mismatch')
        sdc=OUT/'r1_input.sdc'
        require(re.search(r'(?m)^create_clock -name core_clock -period 60\.0000 ',sdc.read_text()) is not None,'Unexpected R1 clock period')
        def header(db, constraints=sdc):
            return f'read_db {{{db}}}\nread_liberty {{{lib}}}\nread_sdc {{{constraints}}}\nset_thread_count 2\nset_propagated_clock [all_clocks]\n'
        state['status']='REPAIR_RUNNING'; checkpoint()
        log=run(exe,'repair',header(OUT/'r1_input.odb')+REPAIR_TCL,7200)
        state['baseline_antenna']=antenna(log,'BASELINE_ANTENNA')
        require(state['baseline_antenna']=={'net':4,'pin':4},'R1 baseline antenna result differs')
        require('NO_REPAIR_RETURNED' not in log,'Tool did not report repair; baseline unchanged')
        state['routing']={k.lower():metric(log,k) for k in ('DRVS','ROUTED','INPUT_RECORDS','ORIGINAL_RECORDS','ADDED_DIODES','BAD_SUPPLY','REQUIRED','MISSING')}
        state['antenna_after']=antenna(log,'FINAL_ANTENNA')
        state['status']='REPAIR_ROUTED_REVIEW'; checkpoint()
        m=state['routing']; require(m['drvs']==0 and m['routed']==1 and m['original_records']==m['input_records'] and m['input_records']>=167617 and m['bad_supply']==0 and m['missing']==0,'Repair routing/connectivity failed')
        for n in ('VDD','VSS'):
            section=log.split('GRID_'+n+'_BEGIN')[1].split('GRID_'+n+'_END')[0]
            require('All shapes on net '+n+' are connected' in section,'Power grid check not confirmed '+n)
        req=set((OUT/'repaired_required_nets.txt').read_text().splitlines())
        require(set((OUT/'multiterminal_signal_nets.txt').read_text().splitlines())<=req,'Original required nets lost')
        require(req==set((OUT/'r1_required_nets.txt').read_text().splitlines()) and len(req)==m['required']==16016,'R1 required net set changed')
        state['repaired_odb_sha256']=sha(OUT/'repaired.odb'); state['status']='REPAIRED_ROUTING_CHECKS_PASS'; checkpoint()
        rules=OUT/'rcx_patterns.rules'; spef=OUT/'repaired.spef'
        h=header(OUT/'repaired.odb',OUT/'repaired.sdc')
        run(exe,'extract',h+f'define_process_corner -ext_model_index 0 X\nextract_parasitics -ext_model_file {{{rules}}}\nwrite_spef {{{spef}}}\nputs EXPERIMENT_DONE\n',1800)
        state['spef_audit']=spef_audit(spef,req); require(state['spef_audit']['missing_required_nets']==0,'Missing SPEF coverage'); state['status']='EXTRACTION_PASS'; checkpoint()
        h+=f'read_spef {{{spef}}}\n'
        log=run(exe,'timing_power',h+'report_parasitic_annotation -report_unannotated\nreport_worst_slack -max -digits 3\nreport_tns -max -digits 3\nreport_checks -path_delay max -group_path_count 3 -digits 3\nreport_worst_slack -min -digits 3\nreport_tns -min -digits 3\nreport_checks -path_delay min -group_path_count 3 -digits 3\nset_power_activity -input -activity 0.1 -duty 0.5\nreport_power\nputs EXPERIMENT_DONE\n',1800)
        state['timing']=parse_sta(log); state['power']=parse_power(log)
        state['timing_met']=all(v>=0 for v in state['timing'].values())
        state['antenna_clean']=state['antenna_after']=={'net':0,'pin':0}
        state['status']='REPAIR_EVALUATED_NOT_SIGNOFF'
        state['improves_r1']=state['antenna_after']['net']<4 and state['antenna_after']['pin']<=4 and state['timing_met']
        state['candidate_accepted']=state['improves_r1'] and state['routing']['drvs']==0 and state['routing']['missing']==0
    except Exception as e:
        state['error']=repr(e); print('STOP:',repr(e),flush=True)
    finally:
        checkpoint(); print(json.dumps(state,indent=2),flush=True)
        try:
            from google.colab import files
            files.download(str(RESULT))
        except ImportError: pass

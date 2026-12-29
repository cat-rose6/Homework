"""Tasks 3N–3P: frozen detailed routing, OpenRCX extraction, extracted STA.
No antenna repair, filler insertion, optimization, or foundry signoff.
"""
from pathlib import Path
import hashlib, json, zipfile, shutil, subprocess, re, urllib.request, tempfile, time
ROOT=Path('/content') if Path('/content').is_dir() else Path.cwd()
OUT=Path(tempfile.mkdtemp(prefix='Qwen35_Task3NP_R1_',dir=ROOT))
RESULT=ROOT/'Qwen35_Task3NP_R1_PostRoute_Results.zip'
M_SHA='8103c1a1cc1964ad43508de52a98c26f5c6c95744ee7606e41b873e9a2e38e0b'
ODB_SHA='cfae99ed5d7a8c3da1e48593c280de886e729aa210cea0e5caf7bac4ef81a384'
LIBSHA='ec0e1067a35c8bf20b11e58d1e8ac53326067e4dac84a125cc1b917a3518d0d9'
COMMIT='5878d792775ec5496f06037b675a3914dc8702a9'
LIBNAME='sky130_fd_sc_hd__tt_025C_1v80.lib'
BASE='https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/'+COMMIT+'/flow/platforms/sky130hd/'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
state={'stage':'3N-3P','revision':'R1','status':'INCOMPLETE','scope':'Frozen detailed routing, OpenRCX extraction and typical-corner extracted STA; no foundry signoff','period_ns':50,'frequency_mhz':20,'router':'TritonRoute','platform_commit':COMMIT,'signal_layers':'met1-met5','clock_layers':'met3-met5','threads':2}

def guide_records(text):
    result={}; name=None; rects=None
    for line in (s.strip() for s in text.splitlines() if s.strip()):
        if name is None:
            require(line not in result and line not in ('(',')'),'Duplicate or invalid guide name'); name=line
        elif rects is None:
            require(line=='(','Missing guide opening parenthesis'); rects=[]
        elif line==')':
            require(bool(rects),'Empty guide'); result[name]=sorted(rects); name=None; rects=None
        else:
            f=line.split(); require(len(f)==5,'Invalid guide rectangle'); rects.append(tuple(f))
    require(name is None,'Truncated guide'); return result

def def_section(text,name):
    m=re.search(r'^'+name+r' (\d+)\s*;\s*\n(.*?)^END '+name+r'\s*$',text,re.M|re.S)
    require(m is not None,'Missing DEF section '+name)
    return int(m.group(1)),m.group(2)

def parse_metrics(log):
    def metric(name):
        matches=re.findall(r'^TASK3N_'+name+r' (\d+)\s*$',log,re.M)
        require(len(matches)==1,'Missing or ambiguous '+name)
        return int(matches[0])
    return {k:metric(k) for k in ('DRVS','IS_ROUTED','CONNECTIVITY_PASS','REQUIRED_NETS','MISSING_WIRE')}

state['stages']={'3N':'NOT_RUN','3O':'NOT_RUN','3P':'NOT_RUN'}

def checkpoint():
    (OUT/'status.json').write_text(json.dumps(state,indent=2))
    tmp=RESULT.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in OUT.iterdir():
            if p.is_file() and p.name not in ('post_grt.odb','post_grt.def',LIBNAME):
                z.write(p,p.name)
    tmp.replace(RESULT)
    print('Checkpoint saved:',RESULT,flush=True)

def run_stage(exe,stage,tcl,timeout):
    path=OUT/(stage+'.tcl'); path.write_text(tcl)
    logpath=OUT/(stage+'.log')
    print('Starting',stage,flush=True)
    with logpath.open('w') as f:
        proc=subprocess.run([exe,'-exit',str(path)],cwd=OUT,stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
    log=logpath.read_text(errors='replace')
    print(log[-6000:],flush=True)
    require(proc.returncode==0 and ('TASK'+stage.upper()+'_DONE') in log,stage+' did not complete; see log')
    require(not re.search(r'\[ERROR(?:\s|\])|^Error:',log,re.M),stage+' reported an error')
    return log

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

def parse_sta(log):
    result={}
    for kind,mode in [('max','setup'),('min','hold')]:
        section=log.split('TASK3P_'+kind+'_BEGIN')[1].split('TASK3P_'+kind+'_END')[0]
        for name,label in [('worst_slack_ns','worst slack'),('tns_ns','tns')]:
            m=re.findall(r'^\s*'+label+r'\s+(?:'+kind+r'\s+)?([-+]?\d+(?:\.\d+)?)\s*$',section,re.M|re.I)
            require(len(m)==1,'Missing timing '+mode+' '+label)
            result[mode+'_'+name]=float(m[0])
    return result

try:
    state['stages']['3N']='RUNNING'
    source=next((p for p in ROOT.glob('Qwen35_Task3M_Global_Routing_Results*.zip') if sha(p)==M_SHA),None)
    require(source is not None,'Upload exact successful Task 3M results ZIP through Colab Files panel')
    with zipfile.ZipFile(source) as z:
        require(z.testzip() is None,'Task 3M archive CRC failure')
        prev=json.loads(z.read('status.json'))
        require(prev['status']=='GLOBAL_ROUTING_PASS_TIMING_MET' and prev['zero_overflow'] and prev['missing_multiterminal_guides']==0,'Task 3M not accepted')
        require(prev['connectivity']=='PASS' and prev['components_count']==25484,'Task 3M connectivity failure')
        for n in ('post_grt.odb','post_grt.sdc','post_grt.def','route.guide','multiterminal_signal_nets.txt'):
            (OUT/n).write_bytes(z.read(n))
    require(sha(OUT/'post_grt.odb')==ODB_SHA,'Baseline database checksum mismatch')
    require(sha(OUT/'post_grt.sdc')=='27d3843203c0974ea58b05c491f176054a3fe2157abf01820d16ad689df89cf3','Post-global-route SDC checksum mismatch')
    baseline_def=(OUT/'post_grt.def').read_text()
    count,regular=def_section(baseline_def,'NETS')
    require(count==16017 and len(re.findall(r'^\s*-\s+zero_\s+\+ USE GROUND\s*;',regular,re.M))==1,'Expected single empty zero_ DEF entry missing')
    require(not re.search(r'(?<![\w])zero_(?![\w])',(OUT/'post_grt.sdc').read_text()),'SDC refers to zero_; refusing cleanup')
    baseline_guides=guide_records((OUT/'route.guide').read_text())
    required=set((OUT/'multiterminal_signal_nets.txt').read_text().splitlines())
    require(len(required)==16016 and set(baseline_guides)==required,'Baseline guide coverage mismatch')
    state.update(input_m_sha256=sha(source),baseline_odb_sha256=ODB_SHA,baseline_sdc_sha256=sha(OUT/'post_grt.sdc'),baseline_guides_sha256=sha(OUT/'route.guide'),baseline_guide_nets=len(required),global_route_timing=prev['post_grt_timing'])
    exe=shutil.which('openroad'); require(exe is not None,'OpenROAD missing: reuse Colab runtime or reinstall verified DEB')
    version=subprocess.check_output([exe,'-version'],text=True).strip(); require(version==prev['openroad_version'],'OpenROAD version differs from Task 3M'); state['openroad_version']=version
    lib=next((p for p in [ROOT/'Qwen35_Task3H_R3_SKY130_Work'/'source'/LIBNAME,ROOT/'Qwen35_Task3I_Timing_Work'/LIBNAME] if p.is_file() and sha(p)==LIBSHA),None)
    if lib is None:
        lib=OUT/LIBNAME; urllib.request.urlretrieve(BASE+'lib/'+LIBNAME,lib)
    require(sha(lib)==LIBSHA,'Liberty checksum mismatch'); state['liberty_sha256']=LIBSHA
    tcl=f'''read_db {{{OUT/'post_grt.odb'}}}
read_liberty {{{lib}}}
read_sdc {{{OUT/'post_grt.sdc'}}}
set_thread_count 2
set_propagated_clock [all_clocks]
set_routing_layers -signal met1-met5 -clock met3-met5
check_placement -verbose
'''+r'''
proc netname {term} {
    set n [$term getNet]
    if {$n eq "NULL"} {return "__UNCONNECTED__"}
    return [$n getName]
}
proc snapshot {b} {
    set result [dict create]
    foreach i [$b getInsts] {
        set name [$i getName]
        dict set result [list INST $name] [[$i getMaster] getName]
        foreach t [$i getITerms] {
            dict set result [list ITERM $name [[$t getMTerm] getName]] [netname $t]
        }
    }
    foreach t [$b getBTerms] {dict set result [list BTERM [$t getName]] [netname $t]}
    return $result
}
set b [ord::get_db_block]
if {[llength [$b getInsts]] != 25484} {error "Wrong baseline instance count"}
set old [snapshot $b]
# Remove ONLY the verified empty, unused ground placeholder. Do not touch VSS.
set z [$b findNet zero_]
if {$z eq "NULL"} {error "Expected zero_ placeholder missing"}
if {[$z getSigType] ne "GROUND" || [$z isSpecial]} {error "Unexpected zero_ classification"}
if {[llength [$z getITerms]] != 0 || [llength [$z getBTerms]] != 0 || [$z getWire] ne "NULL" || [llength [$z getSWires]] != 0 || [llength [$z getGuides]] != 0} {
    error "zero_ is not empty; refusing to remove it"
}
set old_net_names [list]
foreach n [$b getNets] {lappend old_net_names [$n getName]}
set expected_net_names [lsort [lsearch -all -inline -not -exact $old_net_names zero_]]
odb::dbNet_destroy $z
if {[$b findNet zero_] ne "NULL"} {error "zero_ removal failed"}
set clean [snapshot $b]
if {[dict size $clean] != [dict size $old]} {error "Changed connectivity count during cleanup"}
dict for {key value} $old {
    if {![dict exists $clean $key] || [dict get $clean $key] ne $value} {error "Changed connectivity during cleanup: $key"}
}
set actual_net_names [list]
foreach n [$b getNets] {lappend actual_net_names [$n getName]}
if {[lsort $actual_net_names] ne $expected_net_names} {error "Unexpected net-list change"}
puts "TASK3N_EMPTY_ZERO_REMOVED"
# Standard ORFS detailed route consumes the guides stored in the input ODB.
# Write them back for an independent comparison with the frozen guide file.
write_guides loaded.guide
if {[file size loaded.guide] == 0} {error "No guides in baseline ODB"}
puts "TASK3N_ROUTE_BEGIN"
detailed_route -output_drc detailed_drc.rpt -output_guide_coverage guide_coverage.csv -verbose 1
puts "TASK3N_ROUTE_RETURNED"
# Save the result even if the router reports violations, for later diagnosis.
write_db post_drt.odb
write_def post_drt.def
write_sdc post_drt.sdc
puts "TASK3N_DRVS [detailed_route_num_drvs]"
set routed [design_is_routed -verbose]
puts "TASK3N_IS_ROUTED [expr {$routed ? 1 : 0}]"
set b [ord::get_db_block]
set new [snapshot $b]
if {[dict size $old] != [dict size $new]} {error "Changed connectivity record count"}
dict for {key value} $old {
    if {![dict exists $new $key] || [dict get $new $key] ne $value} {error "Changed connectivity $key"}
}
puts "TASK3N_CONNECTIVITY_PASS [dict size $old]"
set final_net_names [list]
foreach n [$b getNets] {lappend final_net_names [$n getName]}
if {[lsort $final_net_names] ne $expected_net_names} {error "Unexpected net-list change during routing"}
puts "TASK3N_NET_NAMES_PASS"
set total 0
set missing 0
set report [open missing_wire_nets.txt w]
foreach n [$b getNets] {
    if {[$n getSigType] in {POWER GROUND}} {continue}
    if {[llength [$n getITerms]]+[llength [$n getBTerms]] < 2} {continue}
    incr total
    if {[$n getWire] eq "NULL"} {incr missing; puts $report [$n getName]}
}
close $report
puts "TASK3N_REQUIRED_NETS $total"
puts "TASK3N_MISSING_WIRE $missing"
check_placement -verbose
if {[catch {report_wire_length -detailed_route -summary} msg]} {puts "TASK3N_WIRELENGTH_NOTE $msg"}
foreach name {VDD VSS} {
    puts "TASK3N_GRID_${name}_BEGIN"
    if {[catch {check_power_grid -net $name -error_file "grid_${name}_errors.rpt"} msg]} {
        puts "TASK3N_GRID_${name}_ERROR $msg"
    } else {puts "TASK3N_GRID_${name}_RETURNED"}
    puts "TASK3N_GRID_${name}_END"
}
# Diagnostic antenna check only; no repair or architecture modification.
if {[catch {check_antennas -report_file antenna.rpt} msg]} {puts "TASK3N_ANTENNA_NOTE $msg"}
puts "TASK3N_DONE"
'''
    (OUT/'task3n.tcl').write_text(tcl)
    logpath=OUT/'openroad.log'
    print('Running detailed routing. Progress is also recorded in',logpath,flush=True)
    with logpath.open('w') as f:
        p=subprocess.Popen([exe,'-exit',str(OUT/'task3n.tcl')],cwd=OUT,stdout=f,stderr=subprocess.STDOUT)
        start=time.monotonic()
        try:
            while p.poll() is None:
                if time.monotonic()-start>7200: raise TimeoutError('Detailed routing exceeded 7200 seconds')
                try: p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    with logpath.open('rb') as r:
                        r.seek(max(0,logpath.stat().st_size-2000)); tail=r.read().decode(errors='replace').splitlines()
                    print(tail[-1] if tail else 'Router still running',flush=True)
        finally:
            if p.poll() is None: p.kill(); p.wait()
    log=logpath.read_text(errors='replace'); print(log[-10000:],flush=True); state['returncode']=p.returncode
    require(p.returncode==0 and 'TASK3N_DONE' in log and 'TASK3N_ROUTE_RETURNED' in log,'Detailed routing incomplete; see log')
    require(not re.search(r'\[ERROR(?:\s|\])|^Error:',log,re.M),'OpenROAD error reported')
    loaded=guide_records((OUT/'loaded.guide').read_text()); require(loaded==baseline_guides,'Reloaded ODB guides differ from frozen Task 3M guides'); state['guide_integrity']='PASS'
    require('TASK3N_EMPTY_ZERO_REMOVED' in log and 'TASK3N_NET_NAMES_PASS' in log,'Missing cleanup audit')
    state['empty_net_cleanup']={'removed':'zero_','baseline_regular_nets':16017,'expected_final_regular_nets':16016,'terminal_connectivity':'unchanged'}
    metrics=parse_metrics(log); state.update({k.lower():v for k,v in metrics.items()})
    require(metrics['CONNECTIVITY_PASS']==167617,'Changed logical connectivity record count')
    require(metrics['REQUIRED_NETS']==16016,'Unexpected required-net count')
    for n in ('post_drt.odb','post_drt.def','post_drt.sdc'):
        require((OUT/n).is_file() and (OUT/n).stat().st_size>0,'Missing '+n)
    a=(OUT/'post_grt.def').read_text(); b=(OUT/'post_drt.def').read_text()
    for section in ('COMPONENTS','PINS','NETS','SPECIALNETS'):
        na,_=def_section(a,section); nb,_=def_section(b,section)
        require(nb==na-(1 if section=='NETS' else 0),'Unexpected DEF '+section+' count'); state[section.lower()+'_count']=nb
        if section in ('NETS','SPECIALNETS'):
            _,before=def_section(a,section); _,after=def_section(b,section)
            names=lambda body:set(re.findall(r'^\s*-\s+(\S+)',body,re.M))
            require(names(after)==names(before)-({'zero_'} if section=='NETS' else set()),'Unexpected DEF '+section+' names')
    state['post_drt_odb_sha256']=sha(OUT/'post_drt.odb')
    for n in ('VDD','VSS'):
        section=log.split(f'TASK3N_GRID_{n}_BEGIN')[1].split(f'TASK3N_GRID_{n}_END')[0]
        state[n.lower()+'_grid_check']='PASS' if f'TASK3N_GRID_{n}_RETURNED' in section and re.search(r'all shapes.*connected',section,re.I) and not re.search(r'\[ERROR|\[WARNING|disconnected|unconnected',section,re.I) else 'REVIEW_LOG'
    state['drc_report_present']=(OUT/'detailed_drc.rpt').is_file()
    state['antenna_report_present']=(OUT/'antenna.rpt').is_file()
    state['status']='DETAILED_ROUTING_PASS_ROUTER_CHECKS' if metrics['DRVS']==0 and metrics['IS_ROUTED']==1 and metrics['MISSING_WIRE']==0 and all(state[n+'_grid_check']=='PASS' for n in ('vdd','vss')) else 'DETAILED_ROUTING_COMPLETED_REVIEW_REQUIRED'
    state['stages']['3N']=state['status']
    checkpoint()
    require(state['status']=='DETAILED_ROUTING_PASS_ROUTER_CHECKS','3N did not meet acceptance criteria: 3O and 3P blocked')
    state['stages']['3O']='RUNNING'
    # The pinned SKY130HD rule file is a symlink to ../sky130hs/rcx_patterns.rules.
    rules=OUT/'rcx_patterns.rules'
    rule_url=BASE.replace('/sky130hd/','/sky130hs/')+'rcx_patterns.rules'
    with urllib.request.urlopen(rule_url,timeout=120) as response:
        rules.write_bytes(response.read())
    require(rules.read_text().startswith('Extraction Rules for OpenRCX'),'Invalid RCX rule file')
    state.update(rcx_rules_url=rule_url,rcx_rules_sha256=sha(rules))
    spef=OUT/'post_route.spef'
    header=f'read_db {{{OUT/"post_drt.odb"}}}\nread_liberty {{{lib}}}\nread_sdc {{{OUT/"post_drt.sdc"}}}\nset_thread_count 2\nset_propagated_clock [all_clocks]\n'
    run_stage(exe,'3o',header+f'define_process_corner -ext_model_index 0 X\nset_extraction_rules_file {{{rules}}}\nextract_parasitics\nwrite_spef {{{spef}}}\nputs "TASK3O_DONE"\n',1800)
    require(spef.is_file() and spef.stat().st_size>0,'SPEF not generated')
    state['spef_audit']=spef_audit(spef,required); state['spef_sha256']=sha(spef)
    state['stages']['3O']='EXTRACTION_COMPLETE' if state['spef_audit']['missing_required_nets']==0 else 'EXTRACTED_COVERAGE_REVIEW'
    state['status']='EXTRACTION_COMPLETE_PENDING_STA'; checkpoint()
    require(state['stages']['3O']=='EXTRACTION_COMPLETE','Required nets missing from SPEF: review before STA')
    state['stages']['3P']='RUNNING'
    # Fresh STA process: load extracted SPEF rather than estimated parasitics.
    require(sha(OUT/'post_drt.odb')==state['post_drt_odb_sha256'],'Routed database changed')
    tcl=header+f'read_spef {{{spef}}}\n'
    tcl+='puts "TASK3P_ANNOTATION_BEGIN"\nreport_parasitic_annotation -report_unannotated\nputs "TASK3P_ANNOTATION_END"\n'
    for kind in ('max','min'):
        tcl+=f'puts "TASK3P_{kind}_BEGIN"\nreport_worst_slack -{kind} -digits 3\nreport_tns -{kind} -digits 3\nreport_checks -path_delay {kind} -group_path_count 5 -digits 3\nputs "TASK3P_{kind}_END"\n'
    tcl+='if {[catch {report_clock_skew} msg]} {puts "Clock skew diagnostic: $msg"}\nif {[catch {report_clock_min_period} msg]} {puts "Clock period diagnostic: $msg"}\nputs "TASK3P_DONE"\n'
    log=run_stage(exe,'3p',tcl,1800)
    timing=parse_sta(log); state['post_route_timing']=timing
    state['annotation_report']=log.split('TASK3P_ANNOTATION_BEGIN')[1].split('TASK3P_ANNOTATION_END')[0].strip()
    state['timing_met']=all(v>=0 for v in timing.values())
    state['stages']['3P']='MEASURED_TIMING_MET' if state['timing_met'] else 'MEASURED_TIMING_VIOLATED'
    state['status']='POST_ROUTE_TIMING_MEASURED_REVIEW_ANNOTATION'
    import csv
    with (OUT/'timing_comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['stage',*timing]); w.writeheader(); w.writerow(dict(stage='3M_global_route',**prev['post_grt_timing'])); w.writerow(dict(stage='3P_extracted_route',**timing))

except Exception as exc:
    for k,v in state['stages'].items():
        if v=='RUNNING': state['stages'][k]='INCOMPLETE'
    state['status']='INCOMPLETE_OR_REVIEW_REQUIRED'
    state['error']=repr(exc); print('INCOMPLETE:',repr(exc),flush=True)
finally:
    checkpoint()
    print(json.dumps(state,indent=2)); print('Saved:',RESULT)
    try:
        from google.colab import files
        files.download(str(RESULT))
    except ImportError: pass

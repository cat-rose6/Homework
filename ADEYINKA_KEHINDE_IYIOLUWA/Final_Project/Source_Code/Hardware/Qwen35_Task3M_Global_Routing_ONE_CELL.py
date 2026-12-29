"""Task 3M: standalone FastRoute global-routing demonstration on frozen Task 3L.
No resizing, antenna repair, filler insertion, detailed routing or signoff.
"""
from pathlib import Path
import hashlib, json, zipfile, shutil, subprocess, re, urllib.request, tempfile, math
ROOT=Path('/content') if Path('/content').is_dir() else Path.cwd()
OUT=Path(tempfile.mkdtemp(prefix='Qwen35_Task3M_',dir=ROOT))
RESULT=ROOT/'Qwen35_Task3M_Global_Routing_Results.zip'
L_SHA='0f7dd9e9249cca9992be2a30d884476e2ecebab63a357ca1a66fefe816ce7f71'
ODB_SHA='7c771ff3551f9d6f166e97f98409b37414ede8b7d25324bf61ba26ea3b6bc0b2'
LIBSHA='ec0e1067a35c8bf20b11e58d1e8ac53326067e4dac84a125cc1b917a3518d0d9'
COMMIT='5878d792775ec5496f06037b675a3914dc8702a9'
LIBNAME='sky130_fd_sc_hd__tt_025C_1v80.lib'
BASE='https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/'+COMMIT+'/flow/platforms/sky130hd/'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
state={'stage':'3M','status':'INCOMPLETE','scope':'Standalone FastRoute global routing, frozen post-PDN design, no physical signoff','period_ns':50,'frequency_mhz':20,'router':'FastRoute','signal_layers':'met1-met5','clock_layers':'met3-met5','layer_adjustment':0.2,'allow_congestion':False,'platform_commit':COMMIT}

def timing(stage):
    return '\n'.join(f'puts "TASK3M_{stage}_{kind}_BEGIN"\nreport_worst_slack -{kind} -digits 3\nreport_tns -{kind} -digits 3\nputs "TASK3M_{stage}_{kind}_END"' for kind in ('max','min'))
def parse_timing(log,stage):
    result={}
    for kind in ('max','min'):
        start=f'TASK3M_{stage}_{kind}_BEGIN'; end=f'TASK3M_{stage}_{kind}_END'
        require(log.count(start)==1 and log.count(end)==1,'Missing timing section '+start)
        section=log.split(start)[1].split(end)[0]
        for name,label in [('worst_slack_ns','worst slack'),('tns_ns','tns')]:
            m=re.findall(r'^\s*'+label+r'\s+(?:'+kind+r'\s+)?([-+]?\d+(?:\.\d+)?)\s*$',section,re.M|re.I)
            require(len(m)==1,'Missing timing '+start+' '+label)
            result[('setup' if kind=='max' else 'hold')+'_'+name]=float(m[0])
    return result

def def_section(text,name):
    m=re.search(r'^'+name+r' (\d+)\s*;\s*\n(.*?)^END '+name+r'\s*$',text,re.M|re.S)
    require(m is not None,'Missing DEF section '+name)
    return int(m.group(1)),m.group(2)

def guide_names(text):
    # Standard guide grammar: net name, opening paren, one or more rectangles, closing paren.
    lines=[x.strip() for x in text.splitlines() if x.strip()]
    result={}; i=0
    while i<len(lines):
        name=lines[i]; i+=1
        require(i<len(lines) and lines[i]=='(','Malformed guide header '+name)
        i+=1; count=0
        while i<len(lines) and lines[i]!=')':
            fields=lines[i].split(); require(len(fields)==5 and all(re.fullmatch(r'-?\d+',v) for v in fields[:4]),'Malformed guide rectangle '+lines[i]); count+=1; i+=1
        require(i<len(lines) and count>0 and name not in result,'Malformed/duplicate guide '+name)
        result[name]=count; i+=1
    return result

try:
    source=next((p for p in ROOT.glob('Qwen35_Task3L_PDN_Results*.zip') if sha(p)==L_SHA),None)
    require(source is not None,'Upload the exact successful Task 3L results ZIP via Colab Files panel')
    with zipfile.ZipFile(source) as z:
        require(z.testzip() is None,'Input ZIP CRC failure')
        prev=json.loads(z.read('status.json'))
        require(prev['status']=='PDN_GENERATED_GRID_CHECKS_PASS' and prev['post_count']==25484 and prev['bad_supply_pins']==0 and prev['timing_met'],'Task 3L not accepted')
        require(prev['original_signal_connectivity']=='PASS' and all(prev[n+'_grid_check']=='PASS' for n in ('vdd','vss')),'Task 3L audit failure')
        for name in ('post_pdn.odb','post_pdn.sdc','post_pdn.def'):
            (OUT/('baseline'+Path(name).suffix)).write_bytes(z.read(name))
    require(sha(OUT/'baseline.odb')==ODB_SHA,'Baseline database checksum mismatch')
    state.update(input_l_sha256=L_SHA,baseline_odb_sha256=ODB_SHA,baseline_sdc_sha256=sha(OUT/'baseline.sdc'))
    exe=shutil.which('openroad'); require(exe is not None,'OpenROAD missing: reuse Colab runtime or reinstall previous verified DEB')
    version=subprocess.check_output([exe,'-version'],text=True).strip(); require(version==prev['openroad_version'],'OpenROAD version differs from Task 3L'); state['openroad_version']=version
    lib=next((p for p in [ROOT/'Qwen35_Task3H_R3_SKY130_Work'/'source'/LIBNAME, ROOT/'Qwen35_Task3I_Timing_Work'/LIBNAME] if p.is_file() and sha(p)==LIBSHA),None)
    if lib is None:
        lib=OUT/LIBNAME; urllib.request.urlretrieve(BASE+'lib/'+LIBNAME,lib)
    require(sha(lib)==LIBSHA,'Liberty checksum mismatch'); state['liberty_sha256']=LIBSHA
    tcl=f'''read_db {{{OUT/'baseline.odb'}}}
read_liberty {{{lib}}}
read_sdc {{{OUT/'baseline.sdc'}}}
set_thread_count 2
set_wire_rc -signal -layer met2
set_wire_rc -clock -layer met3
set_propagated_clock [all_clocks]
check_placement -verbose
estimate_parasitics -placement
{timing('PRE')}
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
set required [open "multiterminal_signal_nets.txt" w]
foreach n [$b getNets] {
    if {[$n getSigType] in {POWER GROUND}} {continue}
    if {[llength [$n getITerms]]+[llength [$n getBTerms]] >= 2} {puts $required [$n getName]}
}
close $required
set_routing_layers -signal met1-met5 -clock met3-met5
set_global_routing_layer_adjustment met1-met5 0.2
# FastRoute deliberately selected; no congestion override, no skipped fanout nets.
global_route -guide_file route.guide -congestion_iterations 50 -congestion_report_file congestion.rpt -verbose
puts "TASK3M_ROUTE_RETURNED"
if {[llength [info commands has_congestion]]} {puts "TASK3M_HAS_CONGESTION [has_congestion]"}
set b [ord::get_db_block]
set new [snapshot $b]
if {[dict size $old] != [dict size $new]} {error "Changed connectivity record count"}
dict for {key value} $old {
    if {![dict exists $new $key] || [dict get $new $key] ne $value} {error "Changed connectivity $key"}
}
puts "TASK3M_CONNECTIVITY_PASS [dict size $old]"
check_placement -verbose
write_guides route.guide
write_db post_grt.odb
write_def post_grt.def
write_sdc post_grt.sdc
if {[llength [info commands write_global_route_segments]]} {
    if {[catch {write_global_route_segments route_segments.txt} msg]} {puts "TASK3M_SEGMENTS_NOTE $msg"}
}
if {[catch {report_wire_length -global_route -summary} msg]} {puts "TASK3M_WIRELENGTH_NOTE $msg"}
estimate_parasitics -global_routing
'''+timing('POST')+r'''
report_checks -path_delay max -digits 3
report_checks -path_delay min -digits 3
foreach name {VDD VSS} {
    puts "TASK3M_GRID_${name}_BEGIN"
    if {[catch {check_power_grid -net $name -error_file "grid_${name}_errors.rpt"} msg]} {
        puts "TASK3M_GRID_${name}_ERROR $msg"
    } else {puts "TASK3M_GRID_${name}_RETURNED"}
    puts "TASK3M_GRID_${name}_END"
}
puts "TASK3M_DONE"
'''
    (OUT/'task3m.tcl').write_text(tcl)
    print('Running frozen-design global routing at 20 MHz...',flush=True)
    logpath=OUT/'openroad.log'
    with logpath.open('w') as f:
        proc=subprocess.run([exe,'-exit',str(OUT/'task3m.tcl')],cwd=OUT,stdout=f,stderr=subprocess.STDOUT,timeout=3600)
    log=logpath.read_text(errors='replace'); print(log[-12000:],flush=True); state['returncode']=proc.returncode
    require(proc.returncode==0 and 'TASK3M_DONE' in log and 'TASK3M_ROUTE_RETURNED' in log,'OpenROAD incomplete; see log')
    require(not re.search(r'\[ERROR(?:\s|\])|^Error:',log,re.M),'OpenROAD error reported')
    m=re.search(r'^TASK3M_CONNECTIVITY_PASS (\d+)$',log,re.M); require(m is not None,'Connectivity audit absent'); state['connectivity_records_preserved']=int(m.group(1))
    state['connectivity']='PASS'
    pre=parse_timing(log,'PRE'); post=parse_timing(log,'POST'); state.update(pre_grt_timing=pre,post_grt_timing=post)
    require(all(abs(pre[k]-prev['post_pdn_timing'][k])<=.05 for k in pre),'Pre-route timing baseline mismatch')
    state['timing_met']=all(v>=0 for v in post.values())
    for n in ('route.guide','post_grt.odb','post_grt.def','post_grt.sdc'):
        require((OUT/n).is_file() and (OUT/n).stat().st_size>0,'Missing '+n)
    a=(OUT/'baseline.def').read_text(); b=(OUT/'post_grt.def').read_text()
    for section in ('COMPONENTS','PINS','NETS','SPECIALNETS'):
        na,_=def_section(a,section); nb,_=def_section(b,section)
        require(na==nb,'Changed DEF '+section+' count'); state[section.lower()+'_count']=nb
    state['post_grt_odb_sha256']=sha(OUT/'post_grt.odb')
    for n in ('VDD','VSS'):
        section=log.split(f'TASK3M_GRID_{n}_BEGIN')[1].split(f'TASK3M_GRID_{n}_END')[0]
        state[n.lower()+'_grid_check']='PASS' if f'TASK3M_GRID_{n}_RETURNED' in section and re.search(r'all shapes.*connected',section,re.I) and not re.search(r'\[ERROR|\[WARNING|disconnected|unconnected',section,re.I) else 'REVIEW_LOG'
    # Explicit overflow evidence: prefer tool API, otherwise final FastRoute Total line.
    m=re.search(r'^TASK3M_HAS_CONGESTION ([01])$',log,re.M)
    totals=re.findall(r'^\s*Total\s+\d+\s+\d+\s+[\d.]+\s*%\s+(\d+)\s*/\s*(\d+)\s*/\s*(\d+)\s*$',log,re.M)
    if totals: state['overflow_table_last']=[int(v) for v in totals[-1]]
    state['zero_overflow']= (m.group(1)=='0') if m else (all(int(v)==0 for v in totals[-1]) if totals else None)
    if m and totals and state['zero_overflow']!=all(int(v)==0 for v in totals[-1]): state['zero_overflow']=None
    # Guide names may differ by DEF escaping; report exact names first, never silently waive missing nets.
    guides=guide_names((OUT/'route.guide').read_text()); required=set((OUT/'multiterminal_signal_nets.txt').read_text().splitlines())
    missing=sorted(required-guides.keys()); (OUT/'missing_guides.txt').write_text('\n'.join(missing))
    state.update(guide_nets=len(guides),guide_rectangles=sum(guides.values()),multiterminal_signal_nets=len(required),missing_multiterminal_guides=len(missing))
    ok=state['zero_overflow'] is True and not missing and all(state[n+'_grid_check']=='PASS' for n in ('vdd','vss'))
    state['status']='GLOBAL_ROUTING_PASS_TIMING_MET' if ok and state['timing_met'] else ('GLOBAL_ROUTING_PASS_TIMING_VIOLATED' if ok else 'GLOBAL_ROUTING_COMPLETED_REVIEW_REQUIRED')
except Exception as exc:
    state['error']=repr(exc); print('INCOMPLETE:',repr(exc),flush=True)
finally:
    (OUT/'status.json').write_text(json.dumps(state,indent=2))
    with zipfile.ZipFile(RESULT,'w',zipfile.ZIP_DEFLATED) as z:
        for p in OUT.iterdir():
            if p.is_file() and p.name not in ('baseline.odb','baseline.def',LIBNAME): z.write(p,p.name)
    print(json.dumps(state,indent=2)); print('Saved:',RESULT)
    try:
        from google.colab import files
        files.download(str(RESULT))
    except ImportError: pass

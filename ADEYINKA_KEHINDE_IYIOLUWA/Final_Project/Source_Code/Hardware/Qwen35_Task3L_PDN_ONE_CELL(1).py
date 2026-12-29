"""Task 3L: experimental late tapcell/PDN insertion on verified Task 3J database.
Not the conventional production floorplan-first sequence; no routing or signoff.
"""
from pathlib import Path
import hashlib, json, zipfile, shutil, subprocess, re, urllib.request, tempfile
ROOT=Path('/content') if Path('/content').is_dir() else Path.cwd()
OUT=Path(tempfile.mkdtemp(prefix='Qwen35_Task3L_',dir=ROOT))
RESULT=ROOT/'Qwen35_Task3L_PDN_Results.zip'
J_SHA='4ae6aa484ed241f7b3d9f712337b7f3eacf76d09fa265368b9635258498be8d6'
K_SHA='aa839d4d9afe4bfa4c7e2d488f920d2d8809124a1d8d872ac7b93d8ff9fa968b'
LIBSHA='ec0e1067a35c8bf20b11e58d1e8ac53326067e4dac84a125cc1b917a3518d0d9'
ODBSHA='3d50be6bc4bb00f0cb6525a08290e0aefd755a49dfb7f9c7db484c3306899afb'
VSHA='0123ba06bb24e775320b898d7105a817ac46c5a388d152a679ecacc409cb4323'
COMMIT='5878d792775ec5496f06037b675a3914dc8702a9'
LIBNAME='sky130_fd_sc_hd__tt_025C_1v80.lib'
BASE='https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/'+COMMIT+'/flow/platforms/sky130hd/'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def findzip(pattern,digest):
    p=next((x for x in ROOT.glob(pattern) if sha(x)==digest),None)
    if p is None: raise RuntimeError('Upload exact verified '+pattern+' to /content via Files panel')
    return p
state={'stage':'3L','status':'INCOMPLETE','scope':'Standalone late tapcell and PDN experiment on exact post-CTS database; no routing, IR-drop analysis or signoff','period_ns':50,'frequency_mhz':20,'orfs_platform_commit':COMMIT}

def timing(stage):
    return '\n'.join(f'puts "TASK3L_{stage}_{kind}_BEGIN"\nreport_worst_slack -{kind} -digits 3\nreport_tns -{kind} -digits 3\nputs "TASK3L_{stage}_{kind}_END"' for kind in ('max','min'))
def parse_timing(log,stage):
    result={}
    for kind in ('max','min'):
        start=f'TASK3L_{stage}_{kind}_BEGIN'; end=f'TASK3L_{stage}_{kind}_END'
        if log.count(start)!=1 or log.count(end)!=1: raise RuntimeError('Missing timing section '+start)
        section=log.split(start)[1].split(end)[0]
        for name,label in [('worst_slack_ns','worst slack'),('tns_ns','tns')]:
            m=re.findall(r'^\s*'+label+r'\s+(?:'+kind+r'\s+)?([-+]?\d+(?:\.\d+)?)\s*$',section,re.M|re.I)
            if len(m)!=1: raise RuntimeError('Missing timing '+start+' '+label)
            result[('setup' if kind=='max' else 'hold')+'_'+name]=float(m[0])
    return result
try:
    j=findzip('Qwen35_Task3J_Clock_Tree_Results*.zip',J_SHA)
    k=findzip('Qwen35_Task3K_PostCTS_Verification_Results*.zip',K_SHA)
    with zipfile.ZipFile(j) as zj, zipfile.ZipFile(k) as zk:
        assert zj.testzip() is None and zk.testzip() is None
        js=json.loads(zj.read('status.json')); ks=json.loads(zk.read('status.json'))
        assert js['status']=='CTS_DEMONSTRATION_COMPLETED_TIMING_MET'
        assert ks['status']=='PASS_POST_CTS_CONNECTIVITY_AND_WORKLOAD_REPLAY' and ks['input_j_sha256']==J_SHA
        assert ks['simulations_passed']==6 and ks['outputs_checked']==384 and ks['post_cts_v_sha256']==VSHA
        assert hashlib.sha256(zj.read('post_cts.v')).hexdigest()==VSHA
        odb=OUT/'baseline.odb'; odb.write_bytes(zj.read('post_cts.odb')); assert sha(odb)==ODBSHA
        sdc=OUT/'baseline.sdc'; sdc.write_bytes(zj.read('post_cts.sdc'))
        rc=[line for line in zj.read('task3j.tcl').decode().splitlines() if line.startswith('set_wire_rc ')]
        assert len(rc)==2
    state.update(input_j_sha256=J_SHA,input_k_sha256=K_SHA,baseline_odb_sha256=ODBSHA,baseline_netlist_sha256=VSHA)
    exe=shutil.which('openroad')
    if not exe: raise RuntimeError('OpenROAD missing: use same Colab runtime or reinstall verified Ubuntu 24.04 DEB')
    version=subprocess.check_output([exe,'-version'],text=True).strip(); assert version==js['openroad_version']; state['openroad_version']=version
    lib=ROOT/'Qwen35_Task3H_R3_SKY130_Work'/'source'/LIBNAME
    if not lib.exists(): lib=ROOT/'Qwen35_Task3I_Timing_Work'/LIBNAME
    if not lib.exists():
        lib=OUT/LIBNAME; urllib.request.urlretrieve(BASE+'lib/'+LIBNAME,lib)
    assert sha(lib)==LIBSHA; state['liberty_sha256']=LIBSHA
    for n in ('tapcell.tcl','global_connect.tcl','pdn.tcl'):
        urllib.request.urlretrieve(BASE+n,OUT/n)
    state['platform_script_sha256']={n:sha(OUT/n) for n in ('tapcell.tcl','global_connect.tcl','pdn.tcl')}
    # Snapshot all non-supply pins, including disconnected dummy-load outputs.
    # Late taps are intentionally a standalone extension to prior CTS; legalize again.
    tcl=f'''read_db {{{odb}}}
read_liberty {{{lib}}}
read_sdc {{{sdc}}}
{chr(10).join(rc)}
set_propagated_clock [all_clocks]
check_placement -verbose
estimate_parasitics -placement
{timing('PRE')}
'''+r'''
set b [ord::get_db_block]
set db [ord::get_db]
proc snapshot {b} {
    set cells [dict create]
    set pins [dict create]
    foreach i [$b getInsts] {
        set name [$i getName]
        dict set cells $name [[$i getMaster] getName]
        foreach t [$i getITerms] {
            set m [$t getMTerm]
            set pn [$m getName]
            if {[$m getSigType] in {POWER GROUND} || $pn in {VDD VSS VDDPE VDDCE VSSE VPWR VPB VGND VNB}} {continue}
            set n [$t getNet]
            set nn "__UNCONNECTED__"
            if {$n ne "NULL"} {set nn [$n getName]}
            dict set pins [list $name $pn] $nn
        }
    }
    return [list $cells $pins]
}
lassign [snapshot $b] old_cells old_pins
if {[dict size $old_cells] != 16244} {error "Wrong CTS input instance count"}
set ::env(TAP_CELL_NAME) sky130_fd_sc_hd__tapvpwrvgnd_1
if {[$db findMaster $::env(TAP_CELL_NAME)] eq "NULL"} {error "Tap master missing"}
'''+f'''
source {{{OUT/'tapcell.tcl'}}}
detailed_placement
check_placement -verbose
puts "TASK3L_TAP_LEGALIZED"
source {{{OUT/'global_connect.tcl'}}}
global_connect
source {{{OUT/'pdn.tcl'}}}
pdngen
puts "TASK3L_PDN_GENERATED"
'''+r'''
set b [ord::get_db_block]
lassign [snapshot $b] new_cells new_pins
set added 0
set supply_pins 0
set bad_supply 0
set fh [open "tap_cells.tsv" w]
puts $fh "instance\tmaster"
dict for {name master} $old_cells {
    if {![dict exists $new_cells $name] || [dict get $new_cells $name] ne $master} {error "Changed or missing original instance $name"}
}
dict for {key net} $old_pins {
    if {![dict exists $new_pins $key] || [dict get $new_pins $key] ne $net} {error "Changed original signal/clock pin $key"}
}
dict for {name master} $new_cells {
    if {![dict exists $old_cells $name]} {
        if {$master ne $::env(TAP_CELL_NAME)} {error "Unexpected new master $master"}
        incr added
        puts $fh "$name\t$master"
    }
}
close $fh
if {$added < 1} {error "No tap cells inserted"}
foreach i [$b getInsts] {
    foreach t [$i getITerms] {
        set m [$t getMTerm]; set pn [$m getName]; set expected ""
        if {[$m getSigType] eq "POWER" || $pn in {VDD VDDPE VDDCE VPWR VPB}} {set expected VDD}
        if {[$m getSigType] eq "GROUND" || $pn in {VSS VSSE VGND VNB}} {set expected VSS}
        if {$expected eq ""} {continue}
        incr supply_pins
        set net [$t getNet]
        if {$net eq "NULL"} {incr bad_supply; continue}
        if {[$net getName] ne $expected} {incr bad_supply}
    }
}
puts "TASK3L_ADDED_TAPS $added"
puts "TASK3L_ORIGINAL_CELLS [dict size $old_cells]"
puts "TASK3L_ORIGINAL_SIGNAL_PINS [dict size $old_pins]"
puts "TASK3L_SUPPLY_PINS $supply_pins"
puts "TASK3L_BAD_SUPPLY_PINS $bad_supply"
if {$supply_pins == 0 || $bad_supply != 0} {error "Power pin assignment audit failed"}
check_placement -verbose
foreach name {VDD VSS} {
    set n [$b findNet $name]
    if {$n eq "NULL"} {error "Missing supply net $name"}
    set count [llength [$n getSWires]]
    puts "TASK3L_${name}_SWIRES $count"
    if {$count < 1} {error "Missing PDN special wires $name"}
}
'''+f'''
write_def {{{OUT/'post_pdn.def'}}}
write_db {{{OUT/'post_pdn.odb'}}}
write_sdc {{{OUT/'post_pdn.sdc'}}}
estimate_parasitics -placement
{timing('POST')}
'''+r'''
foreach name {VDD VSS} {
    puts "TASK3L_GRID_${name}_BEGIN"
    if {[catch {check_power_grid -net $name -error_file "grid_${name}_errors.rpt"} msg]} {
        puts "TASK3L_GRID_${name}_ERROR $msg"
    } else {puts "TASK3L_GRID_${name}_RETURNED"}
    puts "TASK3L_GRID_${name}_END"
}
puts "TASK3L_DONE"
'''
    (OUT/'task3l.tcl').write_text(tcl)
    print('Running late tap-cell / PDN experiment at 20 MHz...',flush=True)
    logpath=OUT/'openroad.log'
    with logpath.open('w') as f: proc=subprocess.run([exe,'-exit',str(OUT/'task3l.tcl')],cwd=OUT,stdout=f,stderr=subprocess.STDOUT,timeout=1800)
    log=logpath.read_text(errors='replace'); print(log[-6000:],flush=True); state['returncode']=proc.returncode
    if proc.returncode or 'TASK3L_DONE' not in log: raise RuntimeError('OpenROAD stopped; see log')
    for name in ('ADDED_TAPS','ORIGINAL_CELLS','ORIGINAL_SIGNAL_PINS','SUPPLY_PINS','BAD_SUPPLY_PINS','VDD_SWIRES','VSS_SWIRES'):
        m=re.search(r'^TASK3L_'+name+r' (\d+)$',log,re.M); assert m; state[name.lower()]=int(m[1])
    assert state['original_cells']==16244 and state['added_taps']>0 and state['bad_supply_pins']==0
    assert state['vdd_swires']>0 and state['vss_swires']>0
    state['post_count']=state['original_cells']+state['added_taps']
    state['original_signal_connectivity']='PASS'
    pre=parse_timing(log,'PRE'); post=parse_timing(log,'POST'); state.update(pre_pdn_timing=pre,post_pdn_timing=post)
    assert abs(pre['setup_worst_slack_ns']-9.522)<=.05 and abs(pre['hold_worst_slack_ns']-.449)<=.05,'CTS timing baseline mismatch'
    for n in ('post_pdn.def','post_pdn.odb','post_pdn.sdc'): assert (OUT/n).stat().st_size>0
    state['post_pdn_odb_sha256']=sha(OUT/'post_pdn.odb')
    state['timing_met']=all(v>=-.0005 for v in post.values())
    # Require explicit positive connectivity message, not merely Tcl command return.
    for n in ('VDD','VSS'):
        section=log.split(f'TASK3L_GRID_{n}_BEGIN')[1].split(f'TASK3L_GRID_{n}_END')[0]
        ok=(f'TASK3L_GRID_{n}_RETURNED' in section and bool(re.search(r'all shapes.*connected',section,re.I)) and not re.search(r'\[ERROR\]|\[WARNING\]|disconnected|unconnected',section,re.I))
        state[f'{n.lower()}_grid_check']='PASS' if ok else 'REVIEW_LOG'
    state['status']='PDN_GENERATED_GRID_CHECKS_PASS' if all(state[n+'_grid_check']=='PASS' for n in ('vdd','vss')) and not re.search(r'\[ERROR\]|^Error:',log,re.M) else 'PDN_GENERATED_REVIEW_GRID_LOGS'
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

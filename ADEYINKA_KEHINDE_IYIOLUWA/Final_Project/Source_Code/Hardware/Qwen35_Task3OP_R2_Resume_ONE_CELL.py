"""Task 3O–3P R2: resume from the verified R1 detailed-route checkpoint.
No rerouting, netlist changes, antenna repair, or manufacturing signoff.
"""
from pathlib import Path
import hashlib, json, zipfile, shutil, subprocess, re, urllib.request, tempfile, time
ROOT=Path('/content') if Path('/content').is_dir() else Path.cwd()
OUT=Path(tempfile.mkdtemp(prefix='Qwen35_Task3OP_R2_',dir=ROOT))
RESULT=ROOT/'Qwen35_Task3OP_R2_Extracted_Timing_Results.zip'
SOURCE_SHA='9f6d52caafeb511549b2738d41ff6096a71dc3996f82d2dac218aaf0d71c7a28'
LIBSHA='ec0e1067a35c8bf20b11e58d1e8ac53326067e4dac84a125cc1b917a3518d0d9'
LIBNAME='sky130_fd_sc_hd__tt_025C_1v80.lib'
COMMIT='5878d792775ec5496f06037b675a3914dc8702a9'
BASE='https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/'+COMMIT+'/flow/platforms/sky130hd/'
EXPECTED={
 'post_drt.odb':'9e5f75eae41777023eeab8a102fddc6800298849a518c45529030feefbfc5c9c',
 'post_drt.def':'2edae7e9342d8f795c812935598f051f4bc9b5aed72841788c638b4a0fbd83f9',
 'post_drt.sdc':'8762ce70e24c7792d41f9caec6a9c2f13c6fc94a2393737d34b1649b67e41762',
 'rcx_patterns.rules':'d5bd9b1077ceac9929416abca272a6d52e51cd9a575453a31d129817bb286476',
 'multiterminal_signal_nets.txt':'299bdf48e86a4061c2f98615a580a464048137ba0e30fb368ea403077e453fa0'}
state={'stage':'3O-3P','revision':'R2','status':'INCOMPLETE','period_ns':50,'frequency_mhz':20,'scope':'Frozen routed database; single extraction model and typical Liberty; antenna violations unresolved; not signoff','stages':{'3N':'NOT_VERIFIED','3O':'NOT_RUN','3P':'NOT_RUN'}}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def checkpoint():
    (OUT/'status.json').write_text(json.dumps(state,indent=2))
    tmp=RESULT.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in OUT.iterdir():
            if p.is_file() and p.name != LIBNAME:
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
    source=next((p for p in ROOT.glob('Qwen35_Task3NP_R1_PostRoute_Results*.zip') if sha(p)==SOURCE_SHA),None)
    require(source is not None,'Upload the exact successful Task 3NP R1 results ZIP via Colab Files panel')
    with zipfile.ZipFile(source) as z:
        require(z.testzip() is None,'Input ZIP CRC failure')
        prev=json.loads(z.read('status.json'))
        require(prev['stages']['3N']=='DETAILED_ROUTING_PASS_ROUTER_CHECKS','Task 3N not passed')
        for k,v in {'drvs':0,'is_routed':1,'missing_wire':0,'required_nets':16016,'components_count':25484,'connectivity_pass':167617,'vdd_grid_check':'PASS','vss_grid_check':'PASS'}.items():
            require(prev[k]==v,'Unexpected routing status: '+k)
        for n in (*EXPECTED,'detailed_drc.rpt','antenna.rpt','missing_wire_nets.txt'):
            (OUT/n).write_bytes(z.read(n))
        (OUT/'source_R1_status.json').write_bytes(z.read('status.json'))
        (OUT/'source_R1_routing.log').write_bytes(z.read('openroad.log'))
        (OUT/'source_R1_extraction_error.log').write_bytes(z.read('3o.log'))
    for n,h in EXPECTED.items(): require(sha(OUT/n)==h,'Checksum mismatch: '+n)
    require((OUT/'detailed_drc.rpt').stat().st_size==0 and (OUT/'missing_wire_nets.txt').stat().st_size==0,'Unexpected routing violations')
    required=set((OUT/'multiterminal_signal_nets.txt').read_text().splitlines())
    require(len(required)==16016,'Wrong required net count')
    state.update(input_r1_sha256=sha(source),post_drt_odb_sha256=EXPECTED['post_drt.odb'],post_drt_sdc_sha256=EXPECTED['post_drt.sdc'],rcx_rules_sha256=EXPECTED['rcx_patterns.rules'],antenna_net_violations=28,antenna_pin_violations=43,global_route_timing=prev['global_route_timing'])
    state['stages']['3N']='REUSED_VERIFIED_ROUTING_CHECKPOINT'
    print('Task 3N checkpoint verified. No rerouting.',flush=True)
    exe=shutil.which('openroad'); require(exe is not None,'OpenROAD missing: reuse Colab runtime or reinstall verified DEB')
    version=subprocess.check_output([exe,'-version'],text=True).strip(); require(version==prev['openroad_version'],'OpenROAD version differs from R1'); state['openroad_version']=version
    lib=next((p for p in [ROOT/'Qwen35_Task3H_R3_SKY130_Work'/'source'/LIBNAME,ROOT/'Qwen35_Task3I_Timing_Work'/LIBNAME] if p.is_file() and sha(p)==LIBSHA),None)
    if lib is None:
        lib=OUT/LIBNAME
        with urllib.request.urlopen(BASE+'lib/'+LIBNAME,timeout=120) as r: lib.write_bytes(r.read())
    require(sha(lib)==LIBSHA,'Liberty checksum mismatch'); state['liberty_sha256']=LIBSHA
    state['stages']['3O']='RUNNING'
    rules=OUT/'rcx_patterns.rules'; spef=OUT/'post_route.spef'
    header=f'read_db {{{OUT/"post_drt.odb"}}}\nread_liberty {{{lib}}}\nread_sdc {{{OUT/"post_drt.sdc"}}}\nset_thread_count 2\nset_propagated_clock [all_clocks]\n'
    # Use the documented legacy syntax on the installed 26Q2 version, rather than a newer standalone setter.
    run_stage(exe,'3o',header+f'define_process_corner -ext_model_index 0 X\nextract_parasitics -ext_model_file {{{rules}}}\nwrite_spef {{{spef}}}\nputs "TASK3O_DONE"\n',1800)
    require(spef.is_file() and spef.stat().st_size>0,'SPEF not generated')
    state['spef_audit']=spef_audit(spef,required); state['spef_sha256']=sha(spef)
    state['stages']['3O']='EXTRACTION_COMPLETE' if state['spef_audit']['missing_required_nets']==0 else 'EXTRACTED_COVERAGE_REVIEW'
    state['status']='EXTRACTION_COMPLETE_PENDING_STA'; checkpoint()
    require(state['stages']['3O']=='EXTRACTION_COMPLETE','Required nets missing from SPEF: review before STA')
    state['stages']['3P']='RUNNING'
    require(sha(OUT/'post_drt.odb')==EXPECTED['post_drt.odb'],'Routed database changed')
    tcl=header+f'read_spef {{{spef}}}\n'
    tcl+='puts "TASK3P_ANNOTATION_BEGIN"\nreport_parasitic_annotation -report_unannotated\nputs "TASK3P_ANNOTATION_END"\n'
    for kind in ('max','min'):
        tcl+=f'puts "TASK3P_{kind}_BEGIN"\nreport_worst_slack -{kind} -digits 3\nreport_tns -{kind} -digits 3\nreport_checks -path_delay {kind} -group_path_count 5 -digits 3\nputs "TASK3P_{kind}_END"\n'
    tcl+='if {[catch {report_clock_skew} msg]} {puts "Clock skew diagnostic: $msg"}\nif {[catch {report_clock_min_period} msg]} {puts "Clock period diagnostic: $msg"}\nputs "TASK3P_DONE"\n'
    log=run_stage(exe,'3p',tcl,1800)
    timing=parse_sta(log); state['post_route_timing']=timing
    state['annotation_report']=log.split('TASK3P_ANNOTATION_BEGIN')[1].split('TASK3P_ANNOTATION_END')[0].strip()
    state['timing_met_reported']=all(v>=0 for v in timing.values())
    state['stages']['3P']='MEASURED_TIMING_MET' if state['timing_met_reported'] else 'MEASURED_TIMING_VIOLATED'
    state['status']='POST_ROUTE_TIMING_MEASURED_REVIEW_ANNOTATION'
    import csv
    with (OUT/'timing_comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['stage',*timing]); w.writeheader(); w.writerow(dict(stage='3M_global_route',**prev['global_route_timing'])); w.writerow(dict(stage='3P_extracted_route',**timing))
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

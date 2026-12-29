"""Frozen post-route timing sweep and vectorless power sensitivity (not signoff)."""
from pathlib import Path
import hashlib, json, zipfile, re, subprocess, shutil, tempfile, urllib.request, csv, math
ROOT=Path('/content')
OUT=Path(tempfile.mkdtemp(prefix='Qwen35_Task3PQ_R3_',dir=ROOT))
RESULT=ROOT/'Qwen35_Task3PQ_R3_Timing_Power_Results.zip'
SOURCE_SHA='711a73a2adc94a7213014cbcf4bccb788653e90f2cc7a4dff89a8947c4cf68c6'
LIBNAME='sky130_fd_sc_hd__tt_025C_1v80.lib'
LIBSHA='ec0e1067a35c8bf20b11e58d1e8ac53326067e4dac84a125cc1b917a3518d0d9'
BASE='https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/5878d792775ec5496f06037b675a3914dc8702a9/flow/platforms/sky130hd/lib/'
EXPECTED={'post_drt.odb':'9e5f75eae41777023eeab8a102fddc6800298849a518c45529030feefbfc5c9c','post_drt.sdc':'8762ce70e24c7792d41f9caec6a9c2f13c6fc94a2393737d34b1649b67e41762','post_route.spef':'7a659c296bb4404deb19108b15e2b7b6b89a801f5032b3fc942b7656f8f5fa2f','post_drt.def':'2edae7e9342d8f795c812935598f051f4bc9b5aed72841788c638b4a0fbd83f9'}
PERIODS=[50,54,55,60,65]
ACTIVITIES=[0.05,0.10,0.20]
state={'stage':'3P-R3/3Q-preliminary','status':'INCOMPLETE','timing_sweep':[], 'power_sensitivity':[], 'scope':'Frozen routed one-lane design, TT Liberty, existing extracted RC, original I/O assumptions; vectorless power only; antenna violations unresolved; not signoff.'}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def write_csv(name, rows):
    if rows:
        with (OUT/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def checkpoint():
    write_csv('timing_sweep.csv',state['timing_sweep']); write_csv('vectorless_power.csv',state['power_sensitivity'])
    (OUT/'status.json').write_text(json.dumps(state,indent=2))
    tmp=RESULT.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in OUT.iterdir():
            if p.is_file() and p.name not in (*EXPECTED,LIBNAME): z.write(p,p.name)
    tmp.replace(RESULT)
    print('Checkpoint:',RESULT,flush=True)
def run(exe,name,tcl):
    p=OUT/(name+'.tcl'); p.write_text(tcl)
    log=OUT/(name+'.log')
    print('Running',name,flush=True)
    with log.open('w') as f: r=subprocess.run([exe,'-exit',str(p)],cwd=OUT,stdout=f,stderr=subprocess.STDOUT,timeout=1800)
    t=log.read_text(errors='replace'); print(t[-3000:],flush=True)
    require(r.returncode==0 and 'EXPERIMENT_DONE' in t and not re.search(r'\[ERROR(?:\s|\])|^Error:',t,re.M),name+' failed; inspect log')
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
if __name__=='__main__':
    try:
        src=next((p for p in ROOT.glob('Qwen35_Task3OP_R2_Extracted_Timing_Results*.zip') if sha(p)==SOURCE_SHA),None)
        require(src is not None,'Upload exact Task3OP R2 results ZIP via Files panel')
        with zipfile.ZipFile(src) as z:
            require(z.testzip() is None,'ZIP CRC failure'); old=json.loads(z.read('status.json'))
            require(old['stages']['3O']=='EXTRACTION_COMPLETE' and old['spef_audit']['required_nets_covered']==16016 and old['spef_audit']['missing_required_nets']==0,'Extraction checkpoint invalid')
            for name in EXPECTED: (OUT/name).write_bytes(z.read(name))
            (OUT/'source_status.json').write_bytes(z.read('status.json'))
        for name,h in EXPECTED.items(): require(sha(OUT/name)==h,'Checksum mismatch '+name)
        state['source_sha256']=SOURCE_SHA; state['source_timing']=old['post_route_timing']; state['antenna_net_violations']=old['antenna_net_violations']; state['antenna_pin_violations']=old['antenna_pin_violations']
        deftext=(OUT/'post_drt.def').read_text(); nets=deftext.split('\nNETS ')[1].split('END NETS')[0]
        pins=re.findall(r'(?m)^\s*(clkload\d+)/([XY])\s*$',old['annotation_report']); require(len(set(pins))==324,'Unexpected annotation list')
        for inst,pin in pins: require(not re.search(r'\(\s*'+re.escape(inst)+r'\s+'+pin+r'\s*\)',nets),'Dummy output connected: '+inst)
        state['annotation_audit']={'unannotated_drivers':len(pins),'connected_dummy_outputs':0,'partially_unannotated':0}
        exe=shutil.which('openroad'); require(exe,'OpenROAD missing; reuse existing runtime')
        ver=subprocess.check_output([exe,'-version'],text=True).strip(); require(ver==old['openroad_version'],'OpenROAD version changed'); state['openroad_version']=ver
        lib=next((p for p in [ROOT/'Qwen35_Task3H_R3_SKY130_Work'/'source'/LIBNAME,ROOT/'Qwen35_Task3I_Timing_Work'/LIBNAME] if p.is_file() and sha(p)==LIBSHA),None)
        if lib is None:
            lib=OUT/LIBNAME
            with urllib.request.urlopen(BASE+LIBNAME,timeout=120) as r: lib.write_bytes(r.read())
        require(sha(lib)==LIBSHA,'Liberty checksum mismatch')
        sdc=(OUT/'post_drt.sdc').read_text()
        def header(period):
            p=OUT/f'period_{period}ns.sdc'; p.write_text(change_period(sdc,period))
            return f'read_db {{{OUT/"post_drt.odb"}}}\nread_liberty {{{lib}}}\nread_sdc {{{p}}}\nset_thread_count 2\nset_propagated_clock [all_clocks]\nread_spef {{{OUT/"post_route.spef"}}}\n'
        for period in PERIODS:
            t=run(exe,f'timing_{period}ns',header(period)+'report_worst_slack -max -digits 3\nreport_tns -max -digits 3\nreport_checks -path_delay max -group_path_count 3 -digits 3 -fields {slew cap fanout}\nreport_worst_slack -min -digits 3\nreport_tns -min -digits 3\nreport_checks -path_delay min -group_path_count 3 -digits 3\nreport_clock_min_period -include_port_paths\nputs EXPERIMENT_DONE\n')
            m=parse_sta(t)
            if period==50: require(all(abs(m[k]-old['post_route_timing'][k])<=.005 for k in m),'50 ns baseline failed replay')
            row=dict(period_ns=period,frequency_mhz=1000/period,**m,timing_met=all(v>=0 for v in m.values())); state['timing_sweep'].append(row); checkpoint()
        passing=[r for r in state['timing_sweep'] if r['timing_met']]; require(passing,'No passing clock target in sweep')
        # Prefer 60 ns, or next slower passing tested point; avoid using a tiny margin for the working target.
        selected=next((r for r in passing if r['period_ns']>=60 and r['setup_worst_slack_ns']>=2),None)
        state['highest_tested_passing_mhz']=passing[0]['frequency_mhz']; state['status']='TIMING_SWEEP_COMPLETE'; checkpoint()
        require(selected is not None,'No working target with >=2 ns setup margin at 60 ns or slower')
        period=selected['period_ns']; state['selected_period_ns']=period; state['selected_frequency_mhz']=1000/period
        for a in ACTIVITIES:
            name=f'power_{period}ns_activity_{a:.2f}'.replace('.','p')
            t=run(exe,name,header(period)+f'set_power_activity -input -activity {a} -duty 0.5\nreport_power\nputs EXPERIMENT_DONE\n')
            m=parse_power(t); state['power_sensitivity'].append(dict(period_ns=period,frequency_mhz=1000/period,input_activity=a,input_duty=0.5,**m)); checkpoint()
        state['status']='TIMING_SWEEP_AND_VECTORLESS_POWER_COMPLETE_NOT_SIGNOFF'
    except Exception as e:
        state['error']=repr(e); print('STOP:',repr(e),flush=True)
    finally:
        checkpoint(); print(json.dumps(state,indent=2),flush=True)
        try:
            from google.colab import files
            files.download(str(RESULT))
        except ImportError: pass

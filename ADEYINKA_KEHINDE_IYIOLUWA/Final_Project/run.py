#!/usr/bin/env python3
"""Submission launcher. Archived evidence is never overwritten."""
from pathlib import Path
import argparse, ast, base64, hashlib, io, json, shutil, subprocess, sys, tempfile, zipfile, zlib

BASE=Path(__file__).resolve().parent
STAGES=json.loads((BASE/'stages.json').read_text())
ARCH=BASE/'Results/Original_Archives'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def signed(v,bits):
    return v-(1<<bits) if v&(1<<(bits-1)) else v
def hex_words(z,name):
    return [int(x,16) for x in z.read(name).decode('ascii').split()]

def verify_mac():
    # Independently decode original packed signed INT4/INT8 vectors and recompute
    # every expected 32-bit dot product using Python integers. This is not RTL simulation.
    n=0
    with zipfile.ZipFile(ARCH/'Qwen35_Task1F_Activation_Integer_MAC_Results.zip') as z:
        for item in json.loads(z.read('integer_mac_vector_manifest.json'))['vectors']:
            a= [signed(v,8) for v in hex_words(z,item['hex_activation'])]
            logical=hex_words(z,item['hex_weight']); bits=item['weight_bits']
            if bits==4:
                w=[signed(v,4) for byte in logical for v in (byte&15,byte>>4)]
            else:
                w=[signed(v,8) for v in logical]
            expected=[signed(v,32) for v in hex_words(z,item['hex_accumulator'])]
            nr,k=item['A_shape']; no,kw=item['W_shape']
            require(k==kw and len(a)==nr*k and len(w)>=no*k,'vector dimensions')
            actual=[sum(a[i*k+t]*w[j*k+t] for t in range(k))
                    for i in range(nr) for j in range(no)]
            require(actual==expected, 'MAC mismatch: '+item['vector_file'])
            print('PASS Python integer MAC:',item['group'],f'W{bits}A8',len(actual),'outputs')
            n+=len(actual)
    return n

def check():
    manifest=json.loads((BASE/'sha256_manifest.json').read_text())
    for name,h in manifest.items():
        p=BASE/name; require(p.is_file() and sha(p)==h,'File hash mismatch: '+name)
    print('PASS: SHA-256 manifest:',len(manifest),'files')
    for p in sorted(ARCH.glob('*.zip')):
        with zipfile.ZipFile(p) as z: require(z.testzip() is None,'Corrupt ZIP: '+p.name)
    print('PASS: archived ZIP integrity:',len(list(ARCH.glob('*.zip'))),'archives')
    num=0
    for p in (BASE/'Source_Code').rglob('*.py'):
        ast.parse(p.read_text(encoding='utf-8'),filename=str(p));num+=1
    print('PASS: Python syntax:',num,'source files')
    # The final Task2J verifier contains a frozen corpus. Verify its embedded
    # checksum and compare all six original synthesized RTL sources to the archive.
    tree=ast.parse((BASE/STAGES['2J']['source']).read_text())
    constants={}
    for stmt in tree.body:
        if isinstance(stmt,ast.Assign) and isinstance(stmt.value,ast.Constant):
            for t in stmt.targets:
                if isinstance(t,ast.Name): constants[t.id]=stmt.value.value
    blob=zlib.decompress(base64.b85decode(constants['BLOB_B85'].encode()))
    require(hashlib.sha256(blob).hexdigest()==constants['EXPECTED_SHA'],'2J embedded corpus checksum')
    with zipfile.ZipFile(io.BytesIO(blob)) as z, zipfile.ZipFile(ARCH/'Qwen35_Task2J_Readback_Policy_Results.zip') as results:
        require(z.testzip() is None,'2J frozen corpus ZIP integrity')
        # Read source hash records from the original result, rather than assuming path layout.
        hashes=json.loads(results.read('source_sha256.json'))
        for name in hashes:
            p=BASE/'Source_Code/RTL'/name
            require(p.is_file() and sha(p)==hashes[name] and p.read_bytes()==results.read(name),'RTL source mismatch: '+name)
    print('PASS: Task2J embedded corpus and archived RTL source consistency')
    # These checkpoints must match hard-coded predecessor hashes in the original replay scripts.
    provenance={
        'Qwen35_Task3H_R3_SKY130_Placement_Results (2).zip':'1a8b1aa3caaeb642b8458d1ea8972f446222ef3e6cf154e10a4318b55ec08d0a',
        'Qwen35_Task3J_Clock_Tree_Results.zip':'4ae6aa484ed241f7b3d9f712337b7f3eacf76d09fa265368b9635258498be8d6',
        'Qwen35_Task3K_PostCTS_Verification_Results.zip':'aa839d4d9afe4bfa4c7e2d488f920d2d8809124a1d8d872ac7b93d8ff9fa968b',
        'Qwen35_Task3L_PDN_Results.zip':'0f7dd9e9249cca9992be2a30d884476e2ecebab63a357ca1a66fefe816ce7f71',
        'Qwen35_Task3M_Global_Routing_Results.zip':'8103c1a1cc1964ad43508de52a98c26f5c6c95744ee7606e41b873e9a2e38e0b',
        'Qwen35_Task3NP_R1_PostRoute_Results.zip':'9f6d52caafeb511549b2738d41ff6096a71dc3996f82d2dac218aaf0d71c7a28',
        'Qwen35_Task3OP_R2_Extracted_Timing_Results(1).zip':'711a73a2adc94a7213014cbcf4bccb788653e90f2cc7a4dff89a8947c4cf68c6',
        'Qwen35_Task3R1_Antenna_Repair_Results.zip':'9f32bf4bb5cf6bc9ac79df0eee6b8d807d8cba59d9952b25b71824be517095fd',
        'Qwen35_Task2F_Integrated_Quant_Results (1).zip':'67ad9e927ac4ca27667669e88940489026b8729a5fd6b59566b8d65113eff445',
    }
    for f,h in provenance.items():require(sha(ARCH/f)==h,'Original checkpoint identity mismatch: '+f)
    print('PASS: exact predecessor archive hashes:',len(provenance))
    n=verify_mac()
    print(f'CHECK PASS: {n} recomputed signed-integer outputs. No fresh RTL, GPU or EDA run is implied.')

def prepare(stage,directory):
    entry=STAGES[stage]; directory=Path(directory).resolve(); directory.mkdir(parents=True,exist_ok=True)
    for f in entry['inputs']:
        a=BASE/f; name=entry.get('aliases',{}).get(a.name,a.name)
        target=directory/name
        if target.exists(): require(sha(target)==sha(a),'Refusing to overwrite a different input: '+str(target))
        else: shutil.copyfile(a,target)
        print('Input ready:',target)
    print('Original source:',BASE/entry['source'])
    print('Work directory:',directory)
    return directory

def rtl():
    # A fresh scratch directory for local execution; original Colab script itself uses /content.
    if Path('/content').is_dir():
        work=Path('/content')
        dest=work/'Qwen35_Task2J_Readback_Policy_Results.zip'
        require(not dest.exists(),'Move existing Task2J output ZIP before running; refusing to overwrite it.')
    else:
        require(shutil.which('iverilog') and shutil.which('vvp'),
                'Icarus Verilog + vvp required. Install them, or run this command in a fresh Google Colab CPU runtime.')
        work=Path(tempfile.mkdtemp(prefix='qwen35_rtl_'))
        dest=work/'Qwen35_Task2J_Readback_Policy_Results.zip'
    subprocess.run([sys.executable,str(BASE/STAGES['2J']['source'])],cwd=work,check=True)
    require(dest.is_file(),'RTL output ZIP not found')
    with zipfile.ZipFile(dest) as z:
        status=json.loads(z.read('status.json'))
        require(status['status']=='PASS','Fresh RTL run failed')
        import csv
        rows=list(csv.DictReader(io.StringIO(z.read('readback_cases.csv').decode())))
        require(len(rows)==48 and all(x['status']=='PASS' for x in rows),'Incomplete RTL run')
    print('RTL PASS: 48 fresh cases. Results:',dest)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('check',help='Offline checksum, syntax, and signed MAC verification (no GPU/EDA)')
    sub.add_parser('rtl',help='Run final 48-case Task2J Icarus Verilog verification')
    sub.add_parser('list',help='List original stages and predecessor archives')
    p=sub.add_parser('prepare',help='Stage exact archived inputs and print original source path.')
    p.add_argument('stage',choices=sorted(STAGES)); p.add_argument('--directory',required=True)
    args=parser.parse_args()
    if args.command=='check':check()
    elif args.command=='rtl':rtl()
    elif args.command=='list':
        for s,e in STAGES.items():print(s,e['source'],' | inputs:',', '.join(e['inputs']) or 'embedded / external model or dataset')
    else:prepare(args.stage,args.directory)
if __name__=='__main__':
    try: main()
    except Exception as e:
        print('ERROR:',str(e),file=sys.stderr);sys.exit(1)

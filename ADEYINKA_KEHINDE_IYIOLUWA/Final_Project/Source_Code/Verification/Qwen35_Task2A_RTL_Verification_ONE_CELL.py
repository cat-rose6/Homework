# TASK 2A — Qwen3.5-0.8B: signed mixed-precision MAC RTL verification
# Python 3; Google Colab CPU runtime is sufficient.
# Upload the Task1F Results ZIP when prompted.
# Installs Icarus Verilog and Yosys if needed in Colab,
# executes six independent RTL numerical tests and checks Yosys synthesis.
# Does NOT claim complete GEMV/attention functionality or power/TOPS/W.

import argparse, csv, io, json, os, shutil, subprocess, sys, tempfile, traceback, zipfile
from pathlib import Path
import numpy as np

RTL_SOURCE = "// Task 2A: signed INT8 activation, selectable signed INT4/INT8 weight,\n// one multiply-accumulate per valid clock, 32-bit accumulator.\n// This is an arithmetic processing element, NOT a complete LLM accelerator.\nmodule int4_int8_mac (\n    input  wire               clk,\n    input  wire               rst_n,\n    input  wire               start,\n    input  wire               valid,\n    input  wire               weight_is_int4,\n    input  wire signed [7:0]  activation,\n    input  wire signed [7:0]  weight_int8,\n    input  wire        [3:0]  weight_int4,\n    output reg  signed [31:0] accumulator,\n    output reg         [31:0] mac_count\n);\n    wire signed [7:0] w4_extended = {{4{weight_int4[3]}}, weight_int4};\n    wire signed [7:0] chosen_weight = weight_is_int4 ? w4_extended : weight_int8;\n    wire signed [15:0] product = activation * chosen_weight;\n    wire signed [31:0] extended_product = {{16{product[15]}}, product};\n\n    always @(posedge clk or negedge rst_n) begin\n        if (!rst_n) begin\n            accumulator <= 32'sd0;\n            mac_count   <= 32'd0;\n        end else if (start) begin\n            accumulator <= 32'sd0;\n            mac_count   <= 32'd0;\n        end else if (valid) begin\n            accumulator <= accumulator + extended_product;\n            mac_count   <= mac_count + 32'd1;\n        end\n    end\nendmodule\n"
TB_SOURCE = '`timescale 1ns/1ps\nmodule tb_int4_int8_mac;\n    localparam MAX_K = 3584;\n    reg clk = 1\'b0;\n    always #5 clk = ~clk;\n    reg rst_n = 1\'b0, start = 1\'b0, valid = 1\'b0;\n    reg weight_is_int4 = 1\'b0;\n    reg signed [7:0] activation = 0, weight_int8 = 0;\n    reg [3:0] weight_int4 = 0;\n    wire signed [31:0] accumulator;\n    wire [31:0] mac_count;\n\n    int4_int8_mac dut (\n        .clk(clk), .rst_n(rst_n), .start(start), .valid(valid),\n        .weight_is_int4(weight_is_int4), .activation(activation),\n        .weight_int8(weight_int8), .weight_int4(weight_int4),\n        .accumulator(accumulator), .mac_count(mac_count)\n    );\n\n    reg [7:0] activation_mem [0:2*MAX_K-1];\n    reg [7:0] weight_mem     [0:8*MAX_K-1];\n    reg [31:0] expected_mem [0:15];\n    reg [8*512-1:0] activation_file, weight_file, expected_file;\n    integer K, MODE4, ai, out_idx, ki, flat_idx, failures=0, tests=0;\n    reg [7:0] packed_byte;\n\n    initial begin\n        if (!$value$plusargs("K=%d", K) ||\n            !$value$plusargs("MODE4=%d", MODE4) ||\n            !$value$plusargs("A_FILE=%s", activation_file) ||\n            !$value$plusargs("W_FILE=%s", weight_file) ||\n            !$value$plusargs("G_FILE=%s", expected_file)) begin\n            $fatal(1, "Missing +K= +MODE4= +A_FILE= +W_FILE= +G_FILE=");\n        end\n        if (K <= 0 || K > MAX_K || (MODE4 != 0 && MODE4 != 1))\n            $fatal(1, "Invalid K or MODE4");\n        $readmemh(activation_file, activation_mem);\n        $readmemh(weight_file, weight_mem);\n        $readmemh(expected_file, expected_mem);\n        repeat (3) @(negedge clk);\n        rst_n = 1\'b1;\n        weight_is_int4 = (MODE4 == 1);\n        for (ai=0; ai<2; ai=ai+1) begin\n            for (out_idx=0; out_idx<8; out_idx=out_idx+1) begin\n                // Clear accumulator on a separate cycle.\n                @(negedge clk);\n                start = 1\'b1;\n                valid = 1\'b0;\n                for (ki=0; ki<K; ki=ki+1) begin\n                    @(negedge clk);\n                    start = 1\'b0;\n                    valid = 1\'b1;\n                    activation = $signed(activation_mem[ai*K+ki]);\n                    flat_idx = out_idx*K+ki;\n                    if (MODE4 == 1) begin\n                        packed_byte = weight_mem[flat_idx/2];\n                        weight_int4 = (flat_idx%2 == 0) ? packed_byte[3:0] : packed_byte[7:4];\n                        weight_int8 = 8\'sd0;\n                    end else begin\n                        weight_int8 = $signed(weight_mem[flat_idx]);\n                        weight_int4 = 4\'d0;\n                    end\n                end\n                @(negedge clk);\n                valid = 1\'b0;\n                tests=tests+1;\n                if (accumulator !== $signed(expected_mem[ai*8+out_idx])) begin\n                    failures=failures+1;\n                    $display("FAIL ai=%0d row=%0d got=%0d expected=%0d", ai,out_idx,accumulator,$signed(expected_mem[ai*8+out_idx]));\n                end\n                if (mac_count !== K) begin\n                    failures=failures+1;\n                    $display("COUNT FAIL ai=%0d row=%0d got=%0d expected=%0d",ai,out_idx,mac_count,K);\n                end\n            end\n        end\n        if (failures != 0) $fatal(1,"FAILED: %0d errors in %0d vector dot products", failures,tests);\n        $display("PASS: %0d dot products, K=%0d, precision=%0d-bit weights x 8-bit activations",tests,K,MODE4?4:8);\n        $finish;\n    end\nendmodule\n'

def select_archive(cli_arg):
    if cli_arg:
        p=Path(cli_arg).expanduser().resolve()
        if not p.is_file(): raise FileNotFoundError(p)
        return p
    try:
        from google.colab import files
        print("Upload Qwen35_Task1F_Activation_Integer_MAC_Results.zip")
        uploaded=files.upload()
        options=[Path(x) for x in uploaded if x.lower().endswith('.zip')]
        if len(options)!=1:
            raise RuntimeError("Please upload exactly one Task1F results ZIP")
        return options[0].resolve()
    except ImportError:
        options=list(Path('.').glob('Qwen35_Task1F_Activation_Integer_MAC_Results*.zip'))
        if len(options)!=1: raise RuntimeError("Provide --archive /path/to/Task1F.zip")
        return options[0].resolve()

def run_command(args, output, cwd=None):
    print('COMMAND:', ' '.join(map(str,args)), flush=True)
    proc=subprocess.run(args,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    Path(output).write_text(proc.stdout,encoding='utf-8')
    print(proc.stdout[-1500:], flush=True)
    if proc.returncode!=0: raise RuntimeError('Command failed: '+str(args)+' (see '+str(output)+')')
    return proc.stdout

def install_tools_if_needed(workdir, no_install):
    required=['iverilog','vvp','yosys']
    missing=[x for x in required if shutil.which(x) is None]
    if not missing: return
    if no_install: raise RuntimeError('Missing tools: '+', '.join(missing))
    if sys.platform!='linux': raise RuntimeError('Install Icarus Verilog and Yosys for this platform')
    if hasattr(os,'geteuid') and os.geteuid()!=0:
        raise RuntimeError('Need root privileges to apt-install; use Colab runtime')
    run_command(['apt-get','update','-qq'],workdir/'apt_update.log')
    run_command(['apt-get','install','-y','-qq','iverilog','yosys'],workdir/'apt_install.log')
    missing=[x for x in required if shutil.which(x) is None]
    if missing: raise RuntimeError('Still missing tools: '+', '.join(missing))

def audit_and_extract(zf,outdir):
    names=set(zf.namelist())
    manifests=json.loads(zf.read('integer_mac_vector_manifest.json'))
    if manifests.get('status')!='PASS' or len(manifests['vectors'])!=6:
        raise RuntimeError('Task1F vector manifest not complete')
    audit=[]
    for item in manifests['vectors']:
        f=item['vector_file']
        if f not in names: raise RuntimeError('Missing '+f)
        npz=np.load(io.BytesIO(zf.read(f)),allow_pickle=False)
        act=npz['activation_int8'].astype(np.int64)
        weight=npz['weight_int'].astype(np.int64)
        gold=npz['accumulator_int32'].astype(np.int64)
        if act.shape!=(2,int(item['K'])) or weight.shape!=(8,int(item['K'])) or gold.shape!=(2,8):
            raise RuntimeError('Shape mismatch in '+f)
        computed=act@weight.T
        if not np.array_equal(computed,gold): raise RuntimeError('Dot-product mismatch '+f)
        b=int(item['weight_bits']); w=weight.reshape(-1)
        if b==4:
            if w.min()<-8 or w.max()>7: raise RuntimeError('W4 out-of-range in '+f)
            pb=npz['packed_weight_int4_nibbles']
            decoded=np.empty(w.size,dtype=np.int8)
            decoded[0::2]=np.bitwise_and(pb,15).astype(np.int8)
            decoded[1::2]=np.right_shift(pb,4).astype(np.int8)
            decoded=(decoded^8)-8
            if not np.array_equal(decoded,w): raise RuntimeError('INT4 nibble mismatch in '+f)
        elif b==8:
            if w.min()<-128 or w.max()>127: raise RuntimeError('W8 out-of-range in '+f)
        else: raise RuntimeError('Unexpected weight bits '+str(b))
        for k in ['hex_weight','hex_activation','hex_accumulator']:
            if item[k] not in names: raise RuntimeError('Missing '+item[k])
            (outdir/item[k]).write_bytes(zf.read(item[k]))
        expected_lines=(outdir/item['hex_accumulator']).read_text().splitlines()
        values=np.array([int(t,16) if int(t,16)<2**31 else int(t,16)-2**32 for t in expected_lines],dtype=np.int64)
        if not np.array_equal(values,gold.flatten()):raise RuntimeError('Accumulator HEX mismatch '+f)
        wlines=(outdir/item['hex_weight']).read_text().splitlines()
        raw_weight=np.array([int(t,16) for t in wlines],dtype=np.uint8)
        if b==4:
            if not np.array_equal(raw_weight,npz['packed_weight_int4_nibbles']):
                raise RuntimeError('Packed weight HEX mismatch '+f)
        else:
            if not np.array_equal(raw_weight.view(np.int8),weight.flatten()):
                raise RuntimeError('Weight HEX mismatch '+f)
        alines=(outdir/item['hex_activation']).read_text().splitlines()
        if not np.array_equal(np.array([int(t,16) for t in alines],dtype=np.uint8).view(np.int8),act.flatten()):
            raise RuntimeError('Activation HEX mismatch '+f)
        audit.append({'group':item['group'],'weight_bits':b,'K':int(item['K']),
                      'tested_dot_products':16,'max_accumulator_abs':int(np.max(np.abs(computed))),
                      'status':'PYTHON_GOLDEN_PASS'})
    (outdir/'python_golden_audit.json').write_text(json.dumps(audit,indent=2))
    return manifests['vectors'],audit

def run_experiment(archive, no_install=False, python_audit_only=False):
    work=Path(tempfile.mkdtemp(prefix='Qwen35_Task2A_Work_'))
    rtl=work/'int4_int8_mac.v'; tb=work/'tb_int4_int8_mac.sv'
    rtl.write_text(RTL_SOURCE,encoding='utf-8');tb.write_text(TB_SOURCE,encoding='utf-8')
    status={'stage':'TASK_2A','status':'INCOMPLETE','archive_name':archive.name,'tests':[],
            'note':'One serial signed MAC PE, not GEMV, attention, or complete Qwen hardware'}
    try:
        with zipfile.ZipFile(archive) as z:
            pairs,audit=audit_and_extract(z,work)
        status['python_vectors']=audit
        if python_audit_only:
            status['status']='PYTHON_AUDIT_ONLY'; return status,work
        install_tools_if_needed(work,no_install)
        sim=work/'sim.out'
        run_command(['iverilog','-g2012','-s','tb_int4_int8_mac','-o',str(sim),str(rtl),str(tb)], work/'iverilog_compile.log')
        for case in pairs:
            name=case['group']+'_W'+str(case['weight_bits'])+'A8'
            args=['vvp',str(sim),'+K='+str(case['K']),'+MODE4='+str(int(case['weight_bits']==4)),
                  '+A_FILE='+str(work/case['hex_activation']),
                  '+W_FILE='+str(work/case['hex_weight']),
                  '+G_FILE='+str(work/case['hex_accumulator'])]
            output=run_command(args,work/(name+'.log'))
            if 'PASS: 16 dot products' not in output: raise RuntimeError('Missing PASS marker '+name)
            status['tests'].append({'case':name,'status':'RTL_PASS','K':case['K'],'dot_products':16})
        yosys_command='read_verilog '+str(rtl)+'; synth -top int4_int8_mac; stat'
        run_command(['yosys','-p',yosys_command],work/'yosys_synthesis.log')
        status['status']='RTL_6_CASES_PASS_YOSYS_SYNTH_PASS'
        status['total_dot_products']=96
    except Exception:
        status['status']='FAILED'
        status['error']=traceback.format_exc()
        (work/'ERROR.txt').write_text(status['error'])
        print(status['error'],flush=True)
    finally:
        (work/'status.json').write_text(json.dumps(status,indent=2))
    return status,work

def create_zip(work):
    dest=Path.cwd()/'Qwen35_Task2A_RTL_Results.zip'
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in work.iterdir():
            if f.is_file() and f.suffix not in ('.out',): z.write(f,f.name)
    print('Results ZIP:',dest,flush=True)
    try:
        from google.colab import files
        files.download(str(dest))
    except ImportError:
        pass
    return dest

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',type=str,default='')
    parser.add_argument('--no-install',action='store_true')
    parser.add_argument('--python-audit-only',action='store_true')
    args,_=parser.parse_known_args()
    archive=select_archive(args.archive)
    print('Task 2A source:',archive,flush=True)
    status,work=run_experiment(archive,args.no_install,args.python_audit_only)
    create_zip(work)
    print('TASK2A STATUS:',status['status'],flush=True)
    if status['status']=='FAILED':raise RuntimeError('Task 2A failed — inspect downloaded ZIP/ERROR.txt')

if __name__=='__main__':main()

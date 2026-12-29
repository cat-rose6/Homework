# TASK 2B: Mixed-precision parallel GEMV accelerator
# Google Colab CPU, upload Task2A results ZIP. Automatically downloads Task2B ZIP.
# Full K=1024/3584 GEMV tests; PE_COUNT=1/4; small-memory Yosys synthesis demos.
# No power or ASIC area claims, nor full LLM/attention functionality.
import argparse, csv, io, json, os, re, shutil, subprocess, sys, tempfile, traceback, zipfile
from pathlib import Path
import numpy as np

RTL_SOURCE = "// Task 2B: mixed precision GEMV core with N parallel PEs and on-chip buffers.\n// Real signed W4/W8 x A8 integer arithmetic, 32-bit accumulation.\n// W4 weights are packed as 2 signed nibbles per byte (low nibble first).\n// This computes integer GEMV only; it is NOT full attention, scaling,\n// quant/dequant, Gated DeltaNet, nor end-to-end Qwen inference.\nmodule qwen35_gemv_pe (\n    input wire clk, input wire rst_n,\n    input wire clear, input wire mac_en,\n    input wire signed [7:0] activation,\n    input wire [7:0] weight_byte,\n    input wire use_int4, input wire nibble_high,\n    output reg signed [31:0] accumulator\n);\n    wire [3:0] nibble = nibble_high ? weight_byte[7:4] : weight_byte[3:0];\n    wire signed [7:0] w4 = {{4{nibble[3]}}, nibble};\n    wire signed [7:0] weight = use_int4 ? w4 : $signed(weight_byte);\n    wire signed [15:0] product = $signed(activation) * $signed(weight);\n    wire signed [31:0] product_ext = {{16{product[15]}}, product};\n    always @(posedge clk or negedge rst_n) begin\n        if (!rst_n) accumulator <= 32'sd0;\n        else if (clear) accumulator <= 32'sd0;\n        else if (mac_en) accumulator <= accumulator + product_ext;\n    end\nendmodule\n\nmodule qwen35_gemv #(\n    parameter integer K_MAX = 3584,\n    parameter integer N_OUT = 8,\n    parameter integer N_INPUTS = 2,\n    parameter integer LANES = 4\n)(\n    input wire clk, input wire rst_n,\n    input wire start,\n    input wire [11:0] k_length,\n    input wire weight_is_int4,\n    input wire act_we, input wire [15:0] act_addr, input wire [7:0] act_data,\n    input wire weight_we, input wire [15:0] weight_addr, input wire [7:0] weight_data,\n    input wire [4:0] result_addr,\n    output wire signed [31:0] result_data,\n    output reg busy, output reg done,\n    output reg [31:0] active_cycles, output reg [31:0] mac_count\n);\n    // RAM inference depends on the target technology and selected synthesis flow.\n    reg [7:0] act_buffer [0:N_INPUTS*K_MAX-1];\n    reg [7:0] weight_buffer [0:N_OUT*K_MAX-1];\n    reg signed [31:0] result_buffer [0:N_INPUTS*N_OUT-1];\n    assign result_data = result_buffer[result_addr];\n\n    localparam [1:0] S_IDLE=2'd0, S_RUN=2'd1, S_STORE=2'd2;\n    reg [1:0] state;\n    reg [11:0] k_idx;\n    reg [11:0] K_latched;\n    reg mode4;\n    reg [15:0] vec_base, weight_group_base;\n    reg [3:0] row_base, vector_id;\n    wire [7:0] act_this_cycle = act_buffer[vec_base + k_idx];\n    wire [LANES*32-1:0] packed_accumulators;\n    wire clear_pe = (state == S_STORE) || (state == S_IDLE && start && !busy);\n    wire mac_en = state == S_RUN;\n\n    genvar lane;\n    generate for(lane=0;lane<LANES;lane=lane+1) begin: PE\n        wire [15:0] base8 = weight_group_base + lane * K_latched;\n        wire [15:0] base4 = weight_group_base + lane * (K_latched >> 1);\n        wire [15:0] widx = mode4 ? (base4 + (k_idx >> 1)) : (base8 + k_idx);\n        wire [7:0] weight_this_cycle = weight_buffer[widx];\n        wire signed [31:0] lane_sum;\n        qwen35_gemv_pe u_pe (\n            .clk(clk), .rst_n(rst_n), .clear(clear_pe), .mac_en(mac_en),\n            .activation(act_this_cycle), .weight_byte(weight_this_cycle),\n            .use_int4(mode4), .nibble_high(k_idx[0]), .accumulator(lane_sum)\n        );\n        assign packed_accumulators[lane*32 +: 32] = lane_sum;\n    end endgenerate\n\n    integer j;\n    // Buffer writes have no asynchronous reset, allowing memory inference.\n    always @(posedge clk) begin\n        if (act_we && !busy) act_buffer[act_addr] <= act_data;\n        if (weight_we && !busy) weight_buffer[weight_addr] <= weight_data;\n    end\n    integer q;\n    always @(posedge clk) begin\n        if (state == S_STORE)\n            for (q=0;q<LANES;q=q+1)\n                result_buffer[vector_id*N_OUT + row_base+q] <= packed_accumulators[q*32 +: 32];\n    end\n    always @(posedge clk or negedge rst_n) begin\n        if (!rst_n) begin\n            state <= S_IDLE; busy <= 0; done <= 0;\n            k_idx <= 0; K_latched <= 0; mode4 <= 0;\n            vec_base <= 0; weight_group_base <= 0;\n            row_base <= 0; vector_id <= 0;\n            active_cycles <= 0; mac_count <= 0;\n        end else begin\n            case (state)\n                S_IDLE: if (start && !busy && k_length > 0 && k_length <= K_MAX && !k_length[0]) begin\n                    state <= S_RUN; busy <= 1; done <= 0;\n                    K_latched <= k_length; mode4 <= weight_is_int4;\n                    k_idx <= 0; vec_base <= 0; weight_group_base <= 0;\n                    row_base <= 0; vector_id <= 0;\n                    active_cycles <= 0; mac_count <= 0;\n                end\n                S_RUN: begin\n                    active_cycles <= active_cycles + 1;\n                    mac_count <= mac_count + LANES;\n                    if (k_idx == K_latched-1) begin\n                        state <= S_STORE;\n                    end else k_idx <= k_idx + 1;\n                end\n                S_STORE: begin\n                    active_cycles <= active_cycles + 1;\n                    k_idx <= 0;\n                    if (row_base + LANES >= N_OUT) begin\n                        row_base <= 0;\n                        weight_group_base <= 0;\n                        vec_base <= vec_base + K_latched;\n                        if (vector_id == N_INPUTS-1) begin\n                            busy <= 0; done <= 1; state <= S_IDLE;\n                        end else begin\n                            vector_id <= vector_id + 1;\n                            state <= S_RUN;\n                        end\n                    end else begin\n                        row_base <= row_base + LANES;\n                        weight_group_base <= weight_group_base +\n                            (mode4 ? LANES*(K_latched >> 1) : LANES*K_latched);\n                        state <= S_RUN;\n                    end\n                end\n                default: state <= S_IDLE;\n            endcase\n        end\n    end\nendmodule\n"
TB_SOURCE = '`timescale 1ns/1ps\nmodule tb_qwen35_gemv;\n    parameter integer PE_COUNT=4;\n    localparam integer MAX_K=3584, N_OUT=8, N_INPUTS=2;\n    reg clk=0; always #5 clk=~clk;\n    reg rst_n=0, start=0, weight_is_int4=0;\n    reg [11:0] k_length=0;\n    reg act_we=0, weight_we=0;\n    reg [15:0] act_addr=0, weight_addr=0;\n    reg [7:0] act_data=0, weight_data=0;\n    reg [4:0] result_addr=0;\n    wire signed [31:0] result_data;\n    wire busy,done;\n    wire [31:0] active_cycles, mac_count;\n    qwen35_gemv #(.K_MAX(MAX_K),.N_OUT(N_OUT),.N_INPUTS(N_INPUTS),.LANES(PE_COUNT)) dut (\n        .clk(clk),.rst_n(rst_n),.start(start),.k_length(k_length),\n        .weight_is_int4(weight_is_int4),\n        .act_we(act_we),.act_addr(act_addr),.act_data(act_data),\n        .weight_we(weight_we),.weight_addr(weight_addr),.weight_data(weight_data),\n        .result_addr(result_addr),.result_data(result_data),\n        .busy(busy),.done(done),.active_cycles(active_cycles),.mac_count(mac_count)\n    );\n    reg [7:0] a_ref[0:N_INPUTS*MAX_K-1];\n    reg [7:0] w_ref[0:N_OUT*MAX_K-1];\n    reg [31:0] g_ref[0:N_OUT*N_INPUTS-1];\n    reg [8*512-1:0] a_file,w_file,g_file;\n    integer K, MODE4, nw, i, errors=0, guard=0;\n    integer cycles_expected, macs_expected;\n    initial begin\n        if (!$value$plusargs("K=%d",K) || !$value$plusargs("MODE4=%d",MODE4) ||\n            !$value$plusargs("A_FILE=%s",a_file) || !$value$plusargs("W_FILE=%s",w_file) ||\n            !$value$plusargs("G_FILE=%s",g_file)) $fatal(1,"Missing args");\n        if (K<2 || K>MAX_K || (K%2)!=0 || (MODE4!=0 && MODE4!=1)) $fatal(1,"Bad params");\n        if (N_OUT%PE_COUNT!=0) $fatal(1,"Bad PE_COUNT");\n        nw=MODE4 ? N_OUT*K/2 : N_OUT*K;\n        $readmemh(a_file,a_ref,0,N_INPUTS*K-1);\n        $readmemh(w_file,w_ref,0,nw-1);\n        $readmemh(g_file,g_ref,0,N_OUT*N_INPUTS-1);\n        repeat(3) @(negedge clk);\n        rst_n=1;\n        for(i=0;i<N_INPUTS*K;i=i+1) begin\n            @(negedge clk);\n            act_we=1; act_addr=i; act_data=a_ref[i];\n        end\n        @(negedge clk); act_we=0;\n        for(i=0;i<nw;i=i+1) begin\n            @(negedge clk);\n            weight_we=1; weight_addr=i; weight_data=w_ref[i];\n        end\n        @(negedge clk); weight_we=0;\n        @(negedge clk);\n        k_length=K; weight_is_int4=MODE4; start=1;\n        @(negedge clk); start=0;\n        while(done !== 1\'b1 && guard < 2*(N_OUT/PE_COUNT)*(K+1)+20) begin\n            @(negedge clk);\n            guard=guard+1;\n        end\n        if(done !== 1\'b1) $fatal(1,"Timeout waiting for done");\n        cycles_expected=N_INPUTS*(N_OUT/PE_COUNT)*(K+1);\n        macs_expected=N_INPUTS*N_OUT*K;\n        if(active_cycles !== cycles_expected) begin\n            $display("FAIL cycles=%0d expected=%0d",active_cycles,cycles_expected);errors=errors+1;\n        end\n        if(mac_count !== macs_expected) begin\n            $display("FAIL mac_count=%0d expected=%0d",mac_count,macs_expected);errors=errors+1;\n        end\n        for(i=0;i<N_INPUTS*N_OUT;i=i+1) begin\n            result_addr=i;\n            #1;\n            if(result_data !== $signed(g_ref[i])) begin\n                $display("FAIL out=%0d got=%0d expected=%0d",i,result_data,$signed(g_ref[i]));\n                errors=errors+1;\n            end\n        end\n        if(errors!=0) $fatal(1,"FAILED: %0d errors",errors);\n        $display("PASS GEMV: %0d dot products K=%0d W%0dA8 lanes=%0d cycles=%0d macs=%0d",N_INPUTS*N_OUT,K,MODE4?4:8,PE_COUNT,active_cycles,mac_count);\n        $finish;\n    end\nendmodule\n'
DEMO_SOURCE = '// Small-buffer synthesis demonstrations; NOT full-size PPA.\nmodule gemv_pe1_demo(input clk,rst_n,start,weight_is_int4,\n    input [11:0] k_length, input act_we,weight_we,\n    input [15:0] act_addr,weight_addr,\n    input [7:0] act_data,weight_data, input [4:0] result_addr,\n    output signed [31:0] result_data, output busy,done,\n    output [31:0] active_cycles,mac_count);\n    qwen35_gemv #(.K_MAX(8),.N_OUT(8),.N_INPUTS(2),.LANES(1)) dut (.*);\nendmodule\nmodule gemv_pe4_demo(input clk,rst_n,start,weight_is_int4,\n    input [11:0] k_length, input act_we,weight_we,\n    input [15:0] act_addr,weight_addr,\n    input [7:0] act_data,weight_data, input [4:0] result_addr,\n    output signed [31:0] result_data, output busy,done,\n    output [31:0] active_cycles,mac_count);\n    qwen35_gemv #(.K_MAX(8),.N_OUT(8),.N_INPUTS(2),.LANES(4)) dut (.*);\nendmodule\n'

RESULT_ZIP='Qwen35_Task2B_GEMV_Results.zip'
GROUP_K={'gated_attention':1024,'gated_deltanet':1024,'feed_forward':3584}

def get_input_archive(cli):
    if cli:
        f=Path(cli).expanduser().resolve()
        if not f.exists(): raise FileNotFoundError(f)
        return f
    try:
        from google.colab import files
        print('Upload your Qwen35_Task2A_RTL_Results.zip now.',flush=True)
        u=files.upload()
        options=[Path(n).resolve() for n in u if n.lower().endswith('.zip')]
        if len(options)!=1: raise RuntimeError('Upload exactly one Task 2A results ZIP.')
        return options[0]
    except ImportError:
        options=list(Path('.').glob('Qwen35_Task2A_RTL_Results*.zip'))
        if len(options)!=1: raise RuntimeError('Supply --archive /path/to/Task2A.zip')
        return options[0].resolve()

def command(args,logfile):
    print('Running:', ' '.join(map(str,args)),flush=True)
    p=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    Path(logfile).write_text(p.stdout)
    if p.returncode!=0:
        print(p.stdout[-3000:],flush=True)
        raise RuntimeError('Command failed with status '+str(p.returncode)+': '+str(logfile))
    return p.stdout

def require_tools(work):
    need=[n for n in ['iverilog','vvp','yosys'] if shutil.which(n) is None]
    if not need: return
    if sys.platform!='linux' or (hasattr(os,'geteuid') and os.geteuid()!=0):
        raise RuntimeError('Icarus Verilog and Yosys required; use a Google Colab CPU runtime.')
    command(['apt-get','update','-qq'],work/'apt_update.log')
    command(['apt-get','install','-qq','-y','iverilog','yosys'],work/'apt_install.log')
    if any(shutil.which(n) is None for n in ['iverilog','vvp','yosys']):
        raise RuntimeError('EDA installation did not complete.')

def signed8(x): return x-256 if x>=128 else x

def audit_vectors(z,work):
    assert json.loads(z.read('status.json'))['status']=='RTL_6_CASES_PASS_YOSYS_SYNTH_PASS', 'Expected successful Task2A archive'
    rows=[]
    for group,K in GROUP_K.items():
        for bits in (8,4):
            tag=f'{group}_W{bits}A8'
            names=[f'rtl_vectors_{tag}_{what}.hex' for what in ('activation','weight','accumulator')]
            for f in names:
                if f not in z.namelist(): raise ValueError('Missing '+f)
                (work/f).write_bytes(z.read(f))
            a=np.array([signed8(int(s,16)) for s in (work/names[0]).read_text().split()],dtype=np.int64).reshape(2,K)
            if bits==8:
                w=np.array([signed8(int(s,16)) for s in (work/names[1]).read_text().split()],dtype=np.int64).reshape(8,K)
            else:
                b=np.array([int(s,16) for s in (work/names[1]).read_text().split()],dtype=np.uint8)
                if b.size!=8*K//2: raise ValueError('W4 packed byte count mismatch')
                q=np.empty(b.size*2,dtype=np.int64)
                q[0::2]=b & 15
                q[1::2]=b>>4
                w=np.where(q>=8,q-16,q).reshape(8,K)
            ref=np.array([int(s,16) for s in (work/names[2]).read_text().split()],dtype=np.int64)
            ref=np.where(ref>=2**31,ref-2**32,ref).reshape(2,8)
            actual=a@w.T
            if not np.array_equal(ref,actual): raise AssertionError('Python golden mismatch: '+tag)
            rows.append({'case':tag,'K':K,'weight_bits':bits,'checked_dot_products':16,'status':'PYTHON_GOLDEN_PASS'})
    (work/'python_golden_audit.json').write_text(json.dumps(rows,indent=2))
    return rows

def simulate(work):
    rows=[]
    for lanes in (1,4):
        exe=work/f'gemv_pe{lanes}.vvp'
        command(['iverilog','-g2012','-s','tb_qwen35_gemv',
                 f'-Ptb_qwen35_gemv.PE_COUNT={lanes}',
                 '-o',str(exe),str(work/'qwen35_gemv.v'),str(work/'tb_qwen35_gemv.sv')],work/f'compile_pe{lanes}.log')
        for group,K in GROUP_K.items():
            for b in (8,4):
                tag=f'{group}_W{b}A8'
                args=['vvp',str(exe),f'+K={K}',f'+MODE4={1 if b==4 else 0}',
                     f'+A_FILE={work/f"rtl_vectors_{tag}_activation.hex"}',
                     f'+W_FILE={work/f"rtl_vectors_{tag}_weight.hex"}',
                     f'+G_FILE={work/f"rtl_vectors_{tag}_accumulator.hex"}']
                log=work/f'sim_{tag}_PE{lanes}.log'
                out=command(args,log)
                m=re.search(r'PASS GEMV: (\d+) dot products K=(\d+) W(\d+)A8 lanes=(\d+) cycles=(\d+) macs=(\d+)',out)
                if m is None: raise RuntimeError('Missing expected PASS line in '+str(log))
                n,k,wb,p,cyc,mac=map(int,m.groups())
                goal_cyc=2*(8//lanes)*(K+1)
                goal_mac=2*8*K
                if (n,k,wb,p,cyc,mac)!=(16,K,b,lanes,goal_cyc,goal_mac):
                    raise RuntimeError('Unexpected arithmetic or cycles for '+tag+' PE'+str(lanes))
                rows.append({'case':tag,'K':K,'weight_bits':b,'lanes':lanes,
                             'dot_products':n,'active_cycles':cyc,'macs':mac,
                             'ideal_cycle_speedup_vs_serial':(2*8*(K+1))/cyc,
                             'status':'RTL_PASS'})
                print('PASS:',tag,'lanes',lanes,'cycles',cyc,'MACs',mac,flush=True)
    with (work/'simulation_results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    return rows

def synthesis(work):
    results=[]
    for lanes in (1,4):
        top=f'gemv_pe{lanes}_demo'
        script=f'read_verilog -sv {work/"qwen35_gemv.v"} {work/"synth_demo.v"}; hierarchy -check -top {top}; synth -top {top}; check; stat'
        logfile=work/f'yosys_{top}.log'
        output=command(['yosys','-p',script],logfile)
        if 'Found and reported 0 problems' not in output: raise RuntimeError('Yosys check did not pass for '+top)
        results.append({'top':top,'K_MAX':8,'lanes':lanes,'synthesis':'PASS',
                        'note':'Small-buffer generic mapping only; no physical area/timing/power'})
        print('Yosys synthesis PASS:',top,flush=True)
    (work/'yosys_synthesis_summary.json').write_text(json.dumps(results,indent=2))
    return results

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',default=None)
    opt,_=parser.parse_known_args()
    output=Path.cwd()/RESULT_ZIP
    err=None; result={}
    with tempfile.TemporaryDirectory(prefix='Task2B_') as t:
        work=Path(t)
        try:
            archive=get_input_archive(opt.archive)
            result['input_zip']=archive.name
            print('Source:',archive.name,'size',archive.stat().st_size,flush=True)
            (work/'qwen35_gemv.v').write_text(RTL_SOURCE)
            (work/'tb_qwen35_gemv.sv').write_text(TB_SOURCE)
            (work/'synth_demo.v').write_text(DEMO_SOURCE)
            with zipfile.ZipFile(archive) as z:
                result['golden_checks']=audit_vectors(z,work)
            print('Python golden vectors: 96/96 PASS',flush=True)
            require_tools(work)
            result['rtl_tests']=simulate(work)
            result['synthesis']=synthesis(work)
            result['status']='PASS_12_RTL_CASES_AND_2_SMALL_SYNTH_DEMOS'
        except Exception as e:
            err=''.join(traceback.format_exception(type(e),e,e.__traceback__))
            (work/'ERROR.txt').write_text(err)
            result['status']='FAILED'
            result['error']=str(e)
            print('ERROR:',err[-4000:],flush=True)
        (work/'status.json').write_text(json.dumps(result,indent=2))
        (work/'README.txt').write_text(
            'Task 2B: 1/4 lane GEMV, on-chip activation/weight/output buffers.\n'
            'Full K=1024/3584 arithmetic verification against Qwen-derived vectors.\n'
            'Yosys demos use K_MAX=8 (reduced memory) and are NOT complete PPA.\n'
            'Do not interpret simulated cycle counts as measured runtime/latency.\n'
            'Model PPL from Task1F was FAKE quantization; this hardware uses integer activation x integer weight.\n')
        with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
            for file in sorted(work.iterdir()):
                if file.is_file() and file.suffix not in ('.vvp',):
                    z.write(file,file.name)
        print('Created results:',output,'bytes:',output.stat().st_size,flush=True)
    try:
        from google.colab import files
        files.download(str(output))
    except ImportError:
        print('Results ZIP:',output)
    if err: raise RuntimeError('Task 2B stopped; see ERROR.txt inside ZIP.')
    print('TASK 2B COMPLETE: 12 RTL case runs; 2 Yosys synthesis checks.',flush=True)

if __name__=='__main__': main()

# Qwen3.5 Task 2C — Self-attention integer matrix multiplication RTL test and Yosys audit
# Standalone Colab runner. No GPU is needed. Runs 32 deterministic simulation cases.
import os, sys, json, csv, re, math, random, shutil, tempfile, subprocess, traceback, zipfile
from pathlib import Path
from datetime import datetime, timezone

RTL_SOURCE = "// Task 2C: INT8 x INT8 32-bit tiled self-attention matrix-multiply unit.\n// Supports score GEMM Q*K^T and weighted-value GEMM P*V.\n// This does NOT implement softmax, score scaling, DeltaNet, or whole Qwen inference.\nmodule qwen35_attention_pe (\n    input wire clk, input wire rst_n, input wire clear, input wire enable,\n    input wire signed [7:0] lhs, input wire signed [7:0] rhs,\n    output reg signed [31:0] sum\n);\n    wire signed [15:0] product = $signed(lhs) * $signed(rhs);\n    wire signed [31:0] product_ext = {{16{product[15]}},product};\n    always @(posedge clk or negedge rst_n) begin\n        if (!rst_n) sum <= 32'sd0;\n        else if (clear) sum <= 32'sd0;\n        else if (enable) sum <= sum + product_ext;\n    end\nendmodule\n\nmodule qwen35_attention_matmul #(\n    parameter integer MAX_SEQ=8,\n    parameter integer MAX_DIM=16,\n    parameter integer LANES=4\n)(\n    input wire clk, input wire rst_n,\n    input wire start,\n    input wire mode_pv,                // 0: Q*K^T, 1: P*V\n    input wire [7:0] seq_len,          // number of query/key/value tokens\n    input wire [7:0] head_dim,\n    input wire q_we,input wire [15:0] q_addr,input wire [7:0] q_data,\n    input wire k_we,input wire [15:0] k_addr,input wire [7:0] k_data,\n    input wire p_we,input wire [15:0] p_addr,input wire [7:0] p_data,\n    input wire v_we,input wire [15:0] v_addr,input wire [7:0] v_data,\n    input wire [15:0] result_addr,\n    output wire signed [31:0] result_data,\n    output reg busy,output reg done,\n    output reg [31:0] active_cycles,output reg [31:0] mac_count\n);\n    // Reg-file style on-chip buffers for functional verification;\n    // physical SRAM mapping and bandwidth constraints are future work.\n    reg [7:0] q_buffer [0:MAX_SEQ*MAX_DIM-1];\n    reg [7:0] k_buffer [0:MAX_SEQ*MAX_DIM-1];\n    reg [7:0] p_buffer [0:MAX_SEQ*MAX_SEQ-1];\n    reg [7:0] v_buffer [0:MAX_SEQ*MAX_DIM-1];\n    reg signed [31:0] result_buffer [0:MAX_SEQ*MAX_DIM-1];\n    assign result_data = result_buffer[result_addr];\n\n    always @(posedge clk) begin\n        if (!busy) begin\n            if (q_we) q_buffer[q_addr] <= q_data;\n            if (k_we) k_buffer[k_addr] <= k_data;\n            if (p_we) p_buffer[p_addr] <= p_data;\n            if (v_we) v_buffer[v_addr] <= v_data;\n        end\n    end\n\n    localparam [1:0] IDLE=2'd0, RUN=2'd1, STORE=2'd2;\n    reg [1:0] state;\n    reg mode_latched;\n    reg [7:0] n_latched,d_latched;\n    reg [7:0] row_idx,col_base,inner_idx;\n    wire [7:0] out_cols = mode_latched ? d_latched : n_latched;\n    wire [7:0] inner_len = mode_latched ? n_latched : d_latched;\n    wire do_mac = (state==RUN);\n    wire clear_pe = (state==STORE) || (state==IDLE && start && !busy);\n    wire [LANES*32-1:0] packed_sums;\n\n    genvar lane;\n    generate for(lane=0;lane<LANES;lane=lane+1) begin: LANE\n        wire [15:0] col = col_base + lane;\n        wire [15:0] q_index = row_idx * d_latched + inner_idx;\n        wire [15:0] k_index = col * d_latched + inner_idx;\n        wire [15:0] p_index = row_idx * n_latched + inner_idx;\n        wire [15:0] v_index = inner_idx * d_latched + col;\n        wire signed [7:0] lhs = mode_latched ? $signed(p_buffer[p_index]) : $signed(q_buffer[q_index]);\n        wire signed [7:0] rhs = mode_latched ? $signed(v_buffer[v_index]) : $signed(k_buffer[k_index]);\n        wire signed [31:0] lane_sum;\n        qwen35_attention_pe pe(\n            .clk(clk),.rst_n(rst_n),.clear(clear_pe),.enable(do_mac),\n            .lhs(lhs),.rhs(rhs),.sum(lane_sum)\n        );\n        assign packed_sums[lane*32 +: 32] = lane_sum;\n    end endgenerate\n\n    integer j;\n    always @(posedge clk) begin\n        if(state==STORE) begin\n            for(j=0;j<LANES;j=j+1) begin\n                if(col_base+j < out_cols)\n                    result_buffer[row_idx*out_cols + col_base+j] <= packed_sums[j*32 +: 32];\n            end\n        end\n    end\n\n    always @(posedge clk or negedge rst_n) begin\n        if(!rst_n) begin\n            state<=IDLE; busy<=0; done<=0; mode_latched<=0;\n            n_latched<=0; d_latched<=0;\n            row_idx<=0;col_base<=0;inner_idx<=0;\n            active_cycles<=0;mac_count<=0;\n        end else begin\n            case(state)\n              IDLE: if(start && !busy && seq_len>0 && head_dim>0 &&\n                  seq_len<=MAX_SEQ && head_dim<=MAX_DIM &&\n                  ((mode_pv ? head_dim : seq_len) % LANES == 0)) begin\n                  mode_latched<=mode_pv; n_latched<=seq_len;d_latched<=head_dim;\n                  row_idx<=0;col_base<=0;inner_idx<=0;\n                  active_cycles<=0;mac_count<=0;\n                  busy<=1;done<=0;state<=RUN;\n              end\n              RUN: begin\n                  active_cycles<=active_cycles+1;\n                  mac_count<=mac_count+LANES;\n                  if(inner_idx==inner_len-1) state<=STORE;\n                  else inner_idx<=inner_idx+1;\n              end\n              STORE: begin\n                  active_cycles<=active_cycles+1;\n                  inner_idx<=0;\n                  if(col_base+LANES>=out_cols) begin\n                      col_base<=0;\n                      if(row_idx==n_latched-1) begin\n                          state<=IDLE;busy<=0;done<=1;\n                      end else begin\n                          row_idx<=row_idx+1;state<=RUN;\n                      end\n                  end else begin\n                      col_base<=col_base+LANES;state<=RUN;\n                  end\n              end\n              default: state<=IDLE;\n            endcase\n        end\n    end\nendmodule\n"
TB_SOURCE = '`timescale 1ns/1ps\nmodule tb_qwen35_attention;\nparameter integer PE_COUNT=4;\nlocalparam integer MAX_SEQ=8, MAX_DIM=16;\nreg clk=0;always #5 clk=~clk;\nreg rst_n=0,start=0,mode_pv=0;\nreg [7:0] seq_len=0,head_dim=0;\nreg q_we=0,k_we=0,p_we=0,v_we=0;\nreg [15:0] q_addr=0,k_addr=0,p_addr=0,v_addr=0,result_addr=0;\nreg [7:0] q_data=0,k_data=0,p_data=0,v_data=0;\nwire signed [31:0] result_data;\nwire busy,done;\nwire [31:0] active_cycles,mac_count;\nqwen35_attention_matmul #(.MAX_SEQ(MAX_SEQ),.MAX_DIM(MAX_DIM),.LANES(PE_COUNT)) dut (\n    .clk(clk),.rst_n(rst_n),.start(start),.mode_pv(mode_pv),\n    .seq_len(seq_len),.head_dim(head_dim),\n    .q_we(q_we),.q_addr(q_addr),.q_data(q_data),\n    .k_we(k_we),.k_addr(k_addr),.k_data(k_data),\n    .p_we(p_we),.p_addr(p_addr),.p_data(p_data),\n    .v_we(v_we),.v_addr(v_addr),.v_data(v_data),\n    .result_addr(result_addr),.result_data(result_data),\n    .busy(busy),.done(done),.active_cycles(active_cycles),.mac_count(mac_count)\n);\nreg [7:0] q_ref[0:MAX_SEQ*MAX_DIM-1],k_ref[0:MAX_SEQ*MAX_DIM-1];\nreg [7:0] p_ref[0:MAX_SEQ*MAX_SEQ-1],v_ref[0:MAX_SEQ*MAX_DIM-1];\nreg [31:0] gold_ref[0:MAX_SEQ*MAX_DIM-1];\nreg [8*512-1:0] q_file,k_file,p_file,v_file,g_file;\ninteger N,D,MODE,CASE_INDEX,i,output_count,cycles_expected,macs_expected,guard,errors;\ninitial begin\n    guard=0;errors=0;\n    if(!$value$plusargs("N=%d",N)||!$value$plusargs("D=%d",D)||\n       !$value$plusargs("MODE=%d",MODE)||\n       !$value$plusargs("Q_FILE=%s",q_file)||!$value$plusargs("K_FILE=%s",k_file)||\n       !$value$plusargs("P_FILE=%s",p_file)||!$value$plusargs("V_FILE=%s",v_file)||\n       !$value$plusargs("G_FILE=%s",g_file)) $fatal(1,"Missing args");\n    if(N<1||N>MAX_SEQ||D<1||D>MAX_DIM||(MODE!=0&&MODE!=1)||\n       ((MODE?D:N)%PE_COUNT!=0)) $fatal(1,"Bad size/mode");\n    $readmemh(q_file,q_ref,0,N*D-1);\n    $readmemh(k_file,k_ref,0,N*D-1);\n    $readmemh(p_file,p_ref,0,N*N-1);\n    $readmemh(v_file,v_ref,0,N*D-1);\n    output_count=MODE?N*D:N*N;\n    $readmemh(g_file,gold_ref,0,output_count-1);\n    repeat(4) @(negedge clk);\n    rst_n=1;\n    for(i=0;i<N*D;i=i+1) begin\n        @(negedge clk);\n        q_we=1;k_we=1;v_we=1;\n        q_addr=i;k_addr=i;v_addr=i;\n        q_data=q_ref[i];k_data=k_ref[i];v_data=v_ref[i];\n    end\n    @(negedge clk);q_we=0;k_we=0;v_we=0;\n    for(i=0;i<N*N;i=i+1) begin\n        @(negedge clk);p_we=1;p_addr=i;p_data=p_ref[i];\n    end\n    @(negedge clk);p_we=0;\n    @(negedge clk);seq_len=N;head_dim=D;mode_pv=MODE;start=1;\n    @(negedge clk);start=0;\n    cycles_expected=MODE?N*(D/PE_COUNT)*(N+1):N*(N/PE_COUNT)*(D+1);\n    macs_expected=N*N*D;\n    while(done!==1\'b1 && guard<cycles_expected+15) begin\n        @(negedge clk);guard=guard+1;\n    end\n    if(done!==1\'b1) $fatal(1,"Timeout");\n    if(active_cycles!==cycles_expected) begin\n        $display("FAIL cycles=%0d expected=%0d",active_cycles,cycles_expected);errors=errors+1;\n    end\n    if(mac_count!==macs_expected) begin\n        $display("FAIL MACs=%0d expected=%0d",mac_count,macs_expected);errors=errors+1;\n    end\n    for(i=0;i<output_count;i=i+1) begin\n        result_addr=i;#1;\n        if(result_data!==$signed(gold_ref[i])) begin\n            $display("FAIL idx=%0d got=%0d expected=%0d",i,result_data,$signed(gold_ref[i]));\n            errors=errors+1;\n        end\n    end\n    if(errors!=0) $fatal(1,"Mismatches: %0d",errors);\n    $display("PASS ATTENTION mode=%0d N=%0d D=%0d lanes=%0d outputs=%0d cycles=%0d macs=%0d",\n       MODE,N,D,PE_COUNT,output_count,active_cycles,mac_count);\n    $finish;\nend\nendmodule\n'
SYNTH_SOURCE = '// Reduced-buffer generic Yosys synthesis demonstrations; not full PPA.\nmodule attention_lane1_demo(\n    input clk,rst_n,start,mode_pv,input [7:0] seq_len,head_dim,\n    input q_we,k_we,p_we,v_we,\n    input [15:0] q_addr,k_addr,p_addr,v_addr,\n    input [7:0] q_data,k_data,p_data,v_data,\n    input [15:0] result_addr,\n    output signed [31:0] result_data,output busy,done,\n    output [31:0] active_cycles,mac_count\n);\n  qwen35_attention_matmul #(.MAX_SEQ(4),.MAX_DIM(4),.LANES(1)) dut (.*);\nendmodule\nmodule attention_lane4_demo(\n    input clk,rst_n,start,mode_pv,input [7:0] seq_len,head_dim,\n    input q_we,k_we,p_we,v_we,\n    input [15:0] q_addr,k_addr,p_addr,v_addr,\n    input [7:0] q_data,k_data,p_data,v_data,\n    input [15:0] result_addr,\n    output signed [31:0] result_data,output busy,done,\n    output [31:0] active_cycles,mac_count\n);\n  qwen35_attention_matmul #(.MAX_SEQ(4),.MAX_DIM(4),.LANES(4)) dut (.*);\nendmodule\n'

RESULT_ZIP = 'Qwen35_Task2C_Attention_RTL_Results.zip'


def run(cmd, output_path, cwd, timeout=600):
    p = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout)
    t = 'command: ' + ' '.join(map(str,cmd)) + '\nexit_code: '+str(p.returncode)+'\n'+p.stdout+'\n'+p.stderr
    Path(output_path).write_text(t,encoding='utf-8')
    if p.returncode != 0:
        raise RuntimeError('Nonzero exit: '+ ' '.join(map(str,cmd))+'; check '+str(output_path))
    return p.stdout+p.stderr


def install_tools(work):
    if shutil.which('iverilog') and shutil.which('vvp') and shutil.which('yosys'):
        return
    if not shutil.which('apt-get'):
        raise RuntimeError('iverilog and yosys missing and apt-get not available')
    print('Installing Icarus Verilog and Yosys...',flush=True)
    run(['apt-get','update','-qq'],work/'apt_update.log',work,timeout=400)
    run(['apt-get','install','-y','-qq','iverilog','yosys'],work/'apt_install.log',work,timeout=500)
    for t in ['iverilog','vvp','yosys']:
        if not shutil.which(t):raise RuntimeError('Missing required tool after install: '+t)


def n8(a):
    return [(v & 255) for v in a]


def mk_matrices(n,d,variant,seed):
    rng=random.Random(seed)
    stress=(-128,-127,-64,-1,0,1,63,127)
    if variant=='extreme':
        q=[rng.choice(stress) for _ in range(n*d)]
        k=[rng.choice(stress) for _ in range(n*d)]
        v=[rng.choice(stress) for _ in range(n*d)]
        p=[rng.choice(stress) for _ in range(n*n)]
    else:
        q=[rng.randint(-35,35) for _ in range(n*d)]
        k=[rng.randint(-35,35) for _ in range(n*d)]
        v=[rng.randint(-35,35) for _ in range(n*d)]
        p=[]
        for row in range(n):
            logits=[rng.uniform(-1.5,1.5) for _ in range(n)]
            exp=[math.exp(t-max(logits)) for t in logits]
            probs=[int(round(127*x/sum(exp))) for x in exp]
            p.extend(probs)
    return q,k,p,v


def refs(q,k,p,v,n,d,mode):
    if mode==0:
        return [sum(int(q[i*d+t])*int(k[j*d+t]) for t in range(d))
                for i in range(n) for j in range(n)]
    return [sum(int(p[i*n+t])*int(v[t*d+j]) for t in range(n))
            for i in range(n) for j in range(d)]


def hexfile(path,values,width):
    mask=(1<<(width*4))-1
    Path(path).write_text(''.join(f'{(v & mask):0{width}x}\n' for v in values),encoding='ascii')


def main():
    work=Path(tempfile.mkdtemp(prefix='qwen35_task2c_'))
    artifacts=work/'results'
    artifacts.mkdir()
    status={'stage':'Task 2C','model':'Qwen3.5-0.8B','scope':'INT8 QK^T and P*V arithmetic, NOT softmax or complete inference',
            'golden_data':'deterministic synthetic test matrices, NOT actual model Q/K/P/V',
            'cases':[],'yosys':[], 'status':'RUNNING'}
    script_tag='Task2C_RTL_Attention'
    try:
        for name,src in [('qwen35_attention_matmul.v',RTL_SOURCE),('tb_qwen35_attention.sv',TB_SOURCE),('synth_attention_demo.v',SYNTH_SOURCE)]:
            (artifacts/name).write_text(src,encoding='utf-8')
        (artifacts/'README.txt').write_text(
            'Task 2C: INT8 activation matrix multiply Q*K^T and P*V only.\n'
            'P is a supplied quantized stand-in, not an implemented softmax.\n'
            'No scaling, softmax, masking, DeltaNet, dequantization or whole-model inference.\n'
            'Golden test vectors are SYNTHETIC, not extracted attention tensors.\n'
            '32 full RTL simulations for 1/4 lane implementations; small-parameter Yosys checks.\n'
            'Reported computation cycles exclude all buffer uploads. No physical timing, area or power.\n',encoding='utf-8')
        install_tools(work)
        ncases=0
        for lanes in [1,4]:
            compilelog=artifacts/f'iverilog_compile_lanes{lanes}.log'
            run(['iverilog','-g2012','-s','tb_qwen35_attention',
                 '-P',f'tb_qwen35_attention.PE_COUNT={lanes}',
                 '-o',str(work/f'attn_{lanes}.vvp'),
                 str(artifacts/'qwen35_attention_matmul.v'),str(artifacts/'tb_qwen35_attention.sv')],compilelog,work)
            for n in [4,8]:
                for d in [8,16]:
                    for variant in ['normal','extreme']:
                        q,k,p,v=mk_matrices(n,d,variant,seed=20261201+n*19+d*17+(variant=='extreme')*29)
                        for mode in [0,1]:
                            tag=f'{"QKT" if mode==0 else "PV"}_N{n}_D{d}_{variant}_lanes{lanes}'
                            vec=artifacts/'vectors'/tag
                            vec.mkdir(parents=True,exist_ok=True)
                            gold=refs(q,k,p,v,n,d,mode)
                            for key,a,width in [('Q',q,2),('K',k,2),('P',p,2),('V',v,2),('G',gold,8)]:
                                hexfile(vec/f'{key}.hex',a,width)
                            args=['vvp',str(work/f'attn_{lanes}.vvp'),f'+N={n}',f'+D={d}',f'+MODE={mode}']
                            args += [f'+{key}_FILE={vec/f"{key}.hex"}' for key in ['Q','K','P','V','G']]
                            runlog=artifacts/'simulation_logs'/f'{tag}.log'
                            runlog.parent.mkdir(exist_ok=True)
                            out=run(args,runlog,work,timeout=300)
                            passed='PASS ATTENTION' in out
                            if not passed:
                                raise RuntimeError('Missing RTL PASS indicator in '+tag)
                            inner=d if mode==0 else n
                            cols=n if mode==0 else d
                            cycles=n*(cols//lanes)*(inner+1)
                            macs=n*n*d
                            m=re.search(r'cycles=(\d+) macs=(\d+)',out)
                            if not m or int(m.group(1))!=cycles or int(m.group(2))!=macs:
                                raise RuntimeError('Cycle/MAC count mismatch '+tag)
                            row={'case':tag,'mode':'QK^T' if mode==0 else 'P*V','sequence':n,'head_dimension':d,
                                 'variant':variant,'lanes':lanes,'outputs':len(gold),'macs':macs,
                                 'active_cycles':cycles,'status':'RTL_PASS'}
                            status['cases'].append(row)
                            ncases+=1
                            print('PASS',tag,'cycles=',cycles,flush=True)
        with (artifacts/'simulation_summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(status['cases'][0]));w.writeheader();w.writerows(status['cases'])
        # Yosys: generic small on-chip memory demo, NOT physical PPA.
        for lanes,top in [(1,'attention_lane1_demo'),(4,'attention_lane4_demo')]:
            log=artifacts/f'yosys_{top}.log'
            cmd=['yosys','-p',f'read_verilog -sv {artifacts/"qwen35_attention_matmul.v"} {artifacts/"synth_attention_demo.v"}; hierarchy -check -top {top}; proc; opt; memory_map; opt; techmap; opt; abc -g simple; clean; check; stat']
            out=run(cmd,log,work,timeout=600)
            if '0 problems' not in out:
                raise RuntimeError('Yosys check did not confirm 0 problems: '+top)
            status['yosys'].append({'top':top,'max_seq':4,'max_dim':4,'lanes':lanes,'status':'SYNTH_PASS',
                 'note':'generic mapped logic only, not physical PPA'})
            print('PASS Yosys:',top,flush=True)
        status['status']='PASS_32_SIMULATIONS_AND_2_SYNTH_DEMOS'
    except Exception:
        status['status']='FAILED'
        status['error']=traceback.format_exc()
        (artifacts/'ERROR.txt').write_text(status['error'],encoding='utf-8')
        print(status['error'],flush=True)
    finally:
        (artifacts/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
        dest=Path('/content')/RESULT_ZIP if Path('/content').exists() else Path.cwd()/RESULT_ZIP
        with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
            for file in sorted(artifacts.rglob('*')):
                if file.is_file():z.write(file,file.relative_to(artifacts))
        print('\nRESULT ZIP:',dest,flush=True)
        try:
            from google.colab import files
            files.download(str(dest))
        except ImportError:
            print('Colab download unavailable; ZIP saved at:',dest)
    if status['status'].startswith('FAILED'):
        raise RuntimeError('Task 2C failed; see ERROR.txt in result ZIP')
    print('TASK 2C COMPLETE:',status['status'])

if __name__=='__main__':main()

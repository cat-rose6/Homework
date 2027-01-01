# Qwen3.5-0.8B 解码算子的并行乘累加与双缓冲

使用 Linux 或 WSL，在 Final 下执行。保留原始结果时请在副本运行。硬件仿真可以离线使用已有 gate.npz，无需安装大模型。

## 先运行 RTL 自检

安装 Icarus Verilog 12 和 NumPy（本实验为 2.3.5）。在 Final 下运行以下命令。

    python task2/compiler.py

程序在临时目录生成命令流，并编译 4、8、16 路各两种调度的 RTL。看到六行 PASS 即为通过。各项周期数写入 task2/cycles.csv。测试包含真实门控投影片段、合成 QK 和 PV、行列尾块以及饱和边界。参考值来自 NumPy int64 矩阵乘法，验证 INT32 点积和 INT16 缩放结果。不要将补零通道算作有效输出。

## 重跑模型评测

测试环境为 Python 3.12，PyTorch CPU 2.16、Transformers 5.5.0、PyArrow 25。首次下载约 1.75 GB 权重，建议至少 8 GB 可用内存。模型和数据不随包分发。公开来源见下方脚本，校验值见 task1/SHA256SUMS。

    cd task1
    python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install transformers==5.5.0 numpy==2.3.5 pyarrow==25.0.1
    mkdir -p model
    for f in config.json tokenizer.json model.safetensors-00001-of-00001.safetensors; do
      curl -fL "https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/main/$f" -o "model/$f"
    done
    curl -fL https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet -o wiki.parquet
    sha256sum -c SHA256SUMS
    python eval.py model wiki.parquet --windows 4 --length 256
    cd ..

若上游 main 变更，需核对版本后再比较。评测输出 metrics.json 和 gate.npz。更改窗口数后须同步更新报告，重新执行 task2 和 task3/summary.py。PPL 衡量软件伪量化，未包括硬件输出截断。

## 重跑综合与静态时序

在 PATH 中准备 Yosys 0.52、yosys-abc、OpenSTA 2.0.17（sta）。采用 SKY130 HD 典型角。脚本生成的 build 目录包含较大的网表，中间文件不必提交。

    curl -fL https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/master/flow/platforms/sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib -o sky.lib
    sha256sum sky.lib
    export LIB="$PWD/sky.lib"
    bash task3/run.sh
    python task3/summary.py

库文件 SHA256 为 ec0e1067a35c8bf20b11e58d1e8ac53326067e4dac84a125cc1b917a3518d0d9。L 为并行路数，B 为是否重叠预取，B0 仍保留两组寄存器。检查六个 rpt 均无 Error 且有 MET。综合优化器和库版本可能改变结果。功耗为输入活动率假设下的预布局估计，未计外部存储、主机、互连寄生和时钟树。引用数据请注明 32×1024 片段范围。

运行 python task1/error.py 可复算报告中的定点缩放误差。task1/gate.npz 只包含 32 行量化权重和单个输入向量及尺度，来自 Qwen/Qwen3.5-0.8B（Apache-2.0），已进行提取与 INT8 转换。原始许可见 task1/LICENSE-Qwen.txt。

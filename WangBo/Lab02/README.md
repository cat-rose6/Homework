# Lab 02：LiteRISC 简易处理器

本实验按 lec07 的内容，用 Verilog 实现了一个支持 Load、Store、MOV、MAC 四条指令的 16 位单周期处理器，并用神经元计算 `y = b + x1*w1 + x2*w2` 的程序完成仿真。报告见 `LiteRISC简易处理器实验报告.pdf`。

## 结果

测试数据：`b=-7, x1=3, w1=5, x2=-4, w2=-6`，期望 `y = -7 + 3*5 + (-4)*(-6) = 32 = 16'h0020`。

13 条图片指令执行后：

```text
pc = 000D, R5 = 0020, psum = 0020, y = DMEM[6] = 0020
```

随后执行 4 个非零负载的非法 opcode 字和 2 个全零字，RF、DMEM、psum 均保持不变，只有 PC 递增。Icarus Verilog 12.0 编译通过，8 项检查全部 PASS，完整日志在 `ver/sim.log`。

## 文件

| 文件 | 说明 |
|---|---|
| `literisc.v` | 顶层 `LITERISC`：PC、译码、写回选择及各模块互连 |
| `mac_alu.v` | 乘加单元 `MAC_ALU`：有符号乘法、累加器 `psum`、使能 `en` |
| `regfile.v` | 16×16 位寄存器堆，R0 恒为 0，异步复位 |
| `dcmem.v` | 参数化存储器，顶层中分别作为 65536×16 指令存储器和 32×16 数据存储器 |
| `ver/tb_literisc.v` | 自检测试平台：装载程序、检查最终状态和 NOP |
| `ver/filelist.f` | 编译文件列表 |
| `ver/sim.log` | 本次仿真输出 |
| `ver/waveform.png` | 执行阶段 GTKWave 波形截图 |
| `LiteRISC简易处理器实验报告.pdf/.docx` | 实验报告 |

## 运行

在工作目录下使用 Icarus Verilog 12.0：

```powershell
iverilog -g2012 -Wall -Wno-timescale -s tb_literisc -o ver/sim.out -f ver/filelist.f
vvp ver/sim.out
```

`-Wno-timescale` 仅用于关闭原始 RTL 未声明 timescale 的提示。测试平台会先把 DMEM 预置为测试数据，再利用顶层现有的 `inst_wen/instr_in` 写完整个指令存储器，随后让 CPU 从 PC=0 独立运行并自动比对结果。

## 设计说明

- 指令 16 位，寄存器编号 4 位、共 16 个，opcode 3 位。Load 为 `001`，Store 为 `010`，MOV 为 `011`，MAC 为 `100`，其余 opcode 作为 NOP。各字段和每条机器码见报告表 1～表 3。
- `MAC_ALU` 在 `en=1` 时更新 `psum`。`funct=1` 时 `rd=rs2` 且 `psum` 也写成该值，用于装入偏置 b；`funct=0` 时计算 `psum + product` 并累加。与课件原始片段相比，这两处调整是得到正确神经元结果的必要条件。
- `psum` 和存储器没有复位。仿真开始时 `psum` 为 `x`，第一条 `funct=1` 的 MAC（机器码 `8A41`）把它初始化为 `b=FFF9`；DMEM 初值由测试平台预置。若去掉第一条初始化指令，后续 `funct=0` 的乘加结果会不确定。

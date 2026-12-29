# Design and Evaluation of an INT4/INT8 Accelerator for Selected LLM Kernels

**Course:** Introduction of Intelligent Computing Chip and System  
**Student:** ADEYINKA KEHINDE IYIOLUWA  
**Project:** Option 2 — Qwen3.5-0.8B quantization, RTL verification and SKY130HD implementation

## 1. Start here — CPU verification (no GPU, network or package installation)

Extract the submission into a normal directory and open a terminal in `Final_Project`.

```bash
python run.py check
```

This recomputes file checksums, checks every original result archive, parses all included Python source files, checks frozen RTL source identities and exact predecessor checkpoint hashes, and independently decodes signed INT4/INT8 test vectors to recompute **96 integer dot products** using standard-library Python. It is an offline data and arithmetic check, not an RTL simulation or an inference benchmark. Python 3.10+ recommended.

Next, run the actual final RTL verification:

```bash
python run.py rtl
```

This invokes the preserved Task 2J simulation, not the saved result. Install Icarus Verilog (including `vvp`) on a Linux/WSL machine first, e.g. `sudo apt-get install iverilog` on Ubuntu. In a fresh Google Colab CPU runtime the original script attempts to install Icarus Verilog if it is absent; Internet access is needed for that installation. It tests both 1- and 4-lane configurations and three readback policies using matched frozen vectors, and requires 48/48 cases to pass. The launcher reports the output ZIP and does not modify the archived evidence.

**Colab:** manually upload the outer package ZIP to the Files panel, extract it to `/content`, and run the following in notebook cells. A new runtime is recommended for each major experiment.

```python
!unzip -q /content/INT4_INT8_Accelerator_Submission.zip -d /content
!python /content/Final_Project/run.py check
!python /content/Final_Project/run.py rtl
```

## 2. Package layout

| Path | Contents |
|---|---|
| `Source_Code/Quantization/` | Original model-level PTQ scripts for full WikiText-2, mixed precision, calibration, fixed/dynamic A8 and SmoothQuant |
| `Source_Code/RTL/` | Six synthesizable kernel/interface modules, two synthesis wrapper tops, and the final SystemVerilog testbench |
| `Source_Code/Verification/` | Original Task 2A–2J scripts and deterministic frozen input corpus |
| `Source_Code/Hardware/` | Original synthesis, OpenSTA power/timing and OpenROAD physical design scripts |
| `Source_Code/Notebooks/` | Original GPU notebooks |
| `Results/Key_Tables/` | Small, human-readable copies of primary archived CSV/JSON/Tcl/SDC files |
| `Results/Original_Archives/` | Original ZIPs: model evaluation, golden vectors, simulation logs, synthesis reports and mapped netlists, gate VCDs, physical checkpoints, DEF/ODB/SPEF, timing and power evidence |
| `run.py` | New lightweight submission launcher, arithmetic self-check and input staging helper |
| `stages.json` | Maps experiment labels to preserved source and predecessor inputs |
| `sha256_manifest.json` | File hashes for integrity checking |

Final Word, PDF and PowerPoint are submitted separately by the student. The old draft report and slides are not included here.

## 3. Model-level quantization (GPU)

The two headline benchmarks use **different controlled protocols**; compare each quantized policy only with its own baseline.

### A. Weight-only mixed-precision storage and perplexity — Task 1E

Google Colab GPU (fresh runtime, Internet on). From a notebook:

```python
%run /content/Final_Project/Source_Code/Quantization/Qwen35_Task1E_Frozen_Full_Test_ONE_CELL.py
```

Uses all WikiText-2 test tokens, context 2048, stride 512, 2026 seed, selected linear layers and frozen INT4 blocks (3, 8, 9, 13). Original run recorded a T4 and BF16. Revisions of the earlier model were not recorded; exact bit-for-bit agreement across newer model/software or GPU precision is not guaranteed. The scripts download the model and dataset; no full model weights are bundled.

### B. Adaptive activation quantization — Task GHAB

Open `Source_Code/Notebooks/Qwen35_TaskGHAB_Combined_Kaggle.ipynb` as a Kaggle notebook (GPU T4, Internet enabled) and Run All. Alternatively, add the extracted project as a Kaggle dataset and run the included `Qwen35_TaskGHAB_Combined_Kaggle.py` from a notebook using its actual mounted path. The original script writes to `/kaggle/working/Qwen35_TaskGHAB_Combined_Kaggle_Results.zip`. The original dependency versions and model/data revisions are recorded in the archived `run_config.json`; the original script installs several of its dependencies. It requires a functioning CUDA/PyTorch environment. Exact original T4 FP16 comparisons may vary on a BF16-capable GPU.

Task GHAB runs the model test, teacher-forced LAMBADA prediction, and a preliminary scale pilot; prior Task 1G evidence is explicitly historical, not newly executed by GHAB. The full evaluated WikiText-2 test uses context 1024 and stride 512; 512 LAMBADA examples are used. This is fake quantization, not actual integer GPU inference; the adaptive scale is not implemented inside the RTL. The prior-art pilot does not establish novelty.

For a shorter historical diagnostic, Task 1G original Kaggle script and results are also provided. The earlier Task 1F script generates the signed MAC reference corpus in Colab.

## 4. Hardware: replay the original stages

The fast Task 2J test above is recommended first. The original stage scripts are preserved unchanged. For the exact source and input list:

```bash
python run.py list
```

To stage original predecessor results without modifying them, e.g. Task 3F:

```python
!python /content/Final_Project/run.py prepare 3F --directory /content
%cd /content
%run /content/Final_Project/Source_Code/Hardware/Qwen35_Task3F_Matched_Operands_VCD_Power_ONE_CELL.py
```

This reproduces the matched-workload pre-layout gate-level VCD power evaluation using the exact recovered Task 3D archive, Nangate45 Liberty and matched mapped Verilog with original hash checks. OpenSTA, Icarus and the prerequisites may be installed or built by the original script. Internet may be needed. Do not use the SKY130 physical result as a substitute for Nangate45 power data.

### Synthesis and physical evaluation route

For each stage use `python run.py prepare STAGE --directory /content` to copy original inputs, then execute the original script printed by the launcher with `%run "path/to/script.py"` in a Colab notebook. Some older stages intentionally retain their original interactive `files.upload()` calls (especially 2A/2B/2E/2G and 3B/3G). If prompted, select the exact predecessor ZIP from `Results/Original_Archives` shown by `prepare`. Run such cells in the notebook kernel, rather than an isolated shell process. Use a fresh runtime and avoid replacing existing results. Stage 2E also accepts the Task 2D ZIP as a positional argument; other argument options are defined by the original scripts.

| Stage | Original purpose |
|---|---|
| 3A, 3B | Yosys generic synthesis; Nangate45 technology mapping |
| 3C, 3D, 3F | OpenSTA timing, assumption-based power, then matched-operand gate VCD power |
| 3G | SKY130HD technology-mapped area, both lane counts |
| 3H, 3I | One-lane placement, pre-CTS timing |
| 3J, 3K, 3L, 3M | Clock tree, post-CTS verification, PDN, global routing |
| 3NP, 3OP, 3PQ | Detailed routing/initial extraction checkpoint, resumed extracted timing, timing/power sweep |
| 3R1, 3R2 | Two antenna-repair evaluations; final selected routed checkpoint |

The initial 3NP archive is deliberately included **as an incomplete intermediate checkpoint**, because the original 3OP runner resumes from its successfully routed portion. 3I and 3D are recovered archived results. The checksums of successor inputs must match the historic checkpoints; do not substitute newly generated ZIPs without updating the provenance checks as part of a separately documented experiment.

**Final SKY130HD replay** requires OpenROAD **26Q2-1164-g08f67ee5ec**, compatible Linux runtime, access to the pinned ORFS SKY130HD technology files (commit `5878d792775ec5496f06037b675a3914dc8702a9`), and enough CPU time/disk. The original 3H bootstrap script attempts to set up OpenROAD and may ask for a compatible binary. Later scripts require that OpenROAD is already available on PATH. In a compatible Colab CPU runtime:

```python
!openroad -version
!python /content/Final_Project/run.py prepare 3R2 --directory /content
%cd /content
%run "/content/Final_Project/Source_Code/Hardware/Qwen35_Task3R2_Antenna_Repair_ONE_CELL(1).py"
```

This runs from the exact existing 3OP and R1 checkpoints, rather than repeating all synthesis and placement work. The original antenna-repair stage can take substantial time; do not run it merely to view the final result. The original final checkpoint is `Results/Original_Archives/Qwen35_Task3R2_Antenna_Repair_Results.zip`; it contains the routed ODB/DEF, SPEF, timing/power scripts, SDC and original logs.

## 5. Reported original results (not newly simulated at packaging time)

| Result | Original archived value | Evidence |
|---|---|---|
| Selected-weight storage | 995.229696 → 457.746688 MB (54.01% reduction) | 1E policy CSV |
| Weight-only PPL | FP 15.07089; all-INT8 15.12736; mixed04 14.82186 | 1E policy CSV |
| Smooth W8A8 PPL | FP16 16.53595; Smooth W8A8 16.6748 (about +0.84%) | GHAB policy CSV |
| Teacher-forced LAMBADA target exact match | FP16 226/512 (44.14%); Smooth W8A8 224/512 (43.75%) | GHAB LAMBADA CSV |
| Integrated RTL arithmetic | 2176/2176 checks, 16 cases | 2F status |
| Readback verification | 48/48 cases from original Task 2J | 2J status and readback CSV |
| Best matched workload speedup | 683 → 347 cycles, 1.97× | 3F lane comparisons |
| Estimated workload energy reduction | approximately 35–37% pre-layout at ideal 100 MHz | 3F lane comparisons |
| SKY130HD mapped cell area | approx. 174527 → 262778 µm²; four-lane +50.6% | 3G summary |
| Final one-lane typical extracted timing | 60 ns period, +5.219 ns setup, +0.458 ns hold, zero TNS | 3R2 status |
| Final estimated vectorless power | 7.39 mW | 3R2 status |
| Final detailed router DRC / residual antenna | 0 router violations; 2 antenna nets, 3 pins remain | 3R2 status |

These are distinct test scopes, not a fabricated-chip measurement. The selected-weight estimate excludes other model parameters and metadata beyond the reported selected storage calculation. The accelerator implements GEMV, QKᵀ, PV, and fixed-point scaling; it is not complete Qwen inference, softmax/masking or DeltaNet state processing. Internal buffers are register arrays, not characterized SRAM macros. The model-level test was fake quantization; the adaptive software scales have not been integrated into the RTL. Only the reduced-buffer **one-lane** design was physically routed; both versions were synthesized. There is no manufacturing signoff, no fabricated chip, no claim of zero final antenna violations, and no fresh functional replay of the final antenna-repaired netlist. 3K verification is post-CTS. Neither the archived LAMBADA metric nor the RTL pass rate is a universal LLM accuracy figure.

## 6. Sources and environment

Model: Qwen/Qwen3.5-0.8B, downloaded from its model repository; datasets: Salesforce/wikitext (wikitext-2-raw-v1) and the LAMBADA dataset selected in the original GHAB script. Toolchain: Icarus Verilog, Yosys, OpenSTA, OpenROAD and the Nangate45/SKY130HD libraries. External dependencies retain their original owners' licenses and terms. Exact version/revision information is included when the original scripts recorded it; later software downloads, external service availability, and unpinned historical revisions may affect fresh reproduction. The full GPU and physical-design runs were not rerun during packaging.

The original archived bytes and code are kept intact. The newly added scaffolding only organizes inputs, documents replay steps and performs offline checks; it does not alter the experimental model or RTL.


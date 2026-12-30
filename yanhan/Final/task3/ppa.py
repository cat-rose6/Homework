import csv
import json
from pathlib import Path


def evaluate_ppa(lanes):
    root = Path(__file__).resolve().parent
    out = root / "results" / f"yosys_l{lanes}"
    mapping = json.loads((out / "mapping.json").read_text())
    with (out / "sta_metrics.tsv").open(newline="") as f:
        sta = dict(csv.reader(f, delimiter="\t"))
    clock_ns = float(sta["clock_ns"])
    slack_ns = float(sta["worst_setup_slack_ns"])
    power = float(sta["total_power_w"])
    depth = mapping["depth"]
    suffix = f"_l{lanes}_d{depth}_{round(1000 * clock_ns)}ps.saif"
    activity = next((out / "activity").glob("*" + suffix))
    activity_case = activity.name.removesuffix(suffix)

    with (root.parent / "task2" / "results" / "cycles.csv").open(newline="") as f:
        for sample in csv.DictReader(f):
            if (int(sample["lanes"]), int(sample["depth"])) != (lanes, depth):
                continue
            case = sample["case"]
            if not case.startswith(("gemv_", "qk_", "pv_", "real_model_")):
                continue
            row = dict(case=case, lanes=lanes, cell_area_library_units=mapping["area"],
                       worst_setup_slack_ns=slack_ns, total_power_w=power,
                       activity_case=activity_case)
            if slack_ns >= 0:
                latency = int(sample["total_cycles"]) * clock_ns
                gops = 2 * int(sample["macs"]) / latency
                row.update(setup_met_clock_mhz=1000 / clock_ns,
                           latency_including_io_ns=latency,
                           command_latency_ns=int(sample["command_to_done_cycles"]) * clock_ns,
                           throughput_including_io_gops=gops)
                if case == activity_case and power > 0:
                    row.update(case_energy_nj_est=latency * power,
                               case_efficiency_tops_per_w_est=gops / 1000 / power)
            yield row

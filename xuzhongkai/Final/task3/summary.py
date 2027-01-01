"""Combine simulation counts and pre-layout estimates for the gate tile."""
from pathlib import Path
import csv,re
base=Path(__file__).resolve().parent
with (base/'ppa.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['lanes','overlap','area_um2','slack_ns','power_mW','cycles','us','nJ','GOPS_per_W'])
    for i in csv.DictReader((base/'../task2/cycles.csv').open()):
        if i['case']!='gate':continue
        l,b=i['lanes'],i['overlap']
        data=(base/f'L{l}_B{b}.rpt').read_text()
        area=float(re.search(r'Chip area.*: +([0-9.]+)',data)[1])
        slack=float(re.search(r'([-0-9.]+) +slack',data)[1])
        power=float(re.search(r'^Total +(.+)',data,re.M)[1].split()[3])*1000
        cycles=int(i['cycles'])
        us=cycles*0.08
        energy=power*us
        w.writerow([l,b,area,slack,round(power,6),cycles,round(us,3),round(energy,3),round(2*32*1024/energy,3)])

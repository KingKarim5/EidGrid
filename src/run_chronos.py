"""Run several Chronos-2 setups in one go. Usage: python src/run_chronos.py dev|test alone,flag,..."""

import sys, time
import contest as c
from features import build
from common import hourly

F, D = build(hourly().demand_mw)
T = c.targets(D, sys.argv[1])
for n in sys.argv[2].split(","):
    t = time.time()
    c.save(c.chronos(F, D, T, n), n, sys.argv[1])
    print("SAVED", n, round(time.time() - t), "s", flush=True)
print("ALL DONE", flush=True)

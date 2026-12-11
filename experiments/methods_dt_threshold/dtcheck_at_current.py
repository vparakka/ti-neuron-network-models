"""Run dtcheck_all.py at another check current (user request 2026-10-04: rerun the high-field dt test at
0.2000 nA, the I_INJECT of main.py, for all 18 scan dt values). The runner is imported unchanged; only its
I_CHECK is replaced before main() runs, so its burn-ins, reuse check, description and summary all use the new current.
    python3 dtcheck_at_current.py <current nA> --out <new folder>
"""
import os
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dtcheck_all as R
R.I_CHECK = float(sys.argv[1])
sys.argv = [R.__file__] + sys.argv[2:]
R.main()

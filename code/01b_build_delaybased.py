"""Build the delay-based adaptive variant of the Olaya network (SUMO tlType delay_based) as an extra baseline."""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
home, b = find_sumo()
r = subprocess.run([b("netconvert"), "-s", os.path.join(SIM, "olaya.net.xml"), "-o", os.path.join(SIM, "olaya_delaybased.net.xml"),
                    "--tls.rebuild", "--tls.default-type", "delay_based", "--no-warnings"], capture_output=True, text=True)
print("rc", r.returncode, r.stderr[-800:])

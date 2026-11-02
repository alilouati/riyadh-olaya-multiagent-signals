"""Traffic demand for the Olaya network.
Usage: 02_demand.py <scale> <seed> [scenario]
  scale: multiplies the base hourly demand (BASE_VPH); calibrated in 04_calibrate.py
  scenario: peak | incident | metro | emergency  (incident is applied at run time; metro/emergency add vehicles)
Writes sim/routes/<scenario>_s<seed>_x<scale>.rou.xml plus sim/bus.add.xml."""
import os, sys, csv, math, random, subprocess, xml.etree.ElementTree as ET
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
home, b = find_sumo()
import sumolib

BASE_VPH = 6000
scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
scen = sys.argv[3] if len(sys.argv) > 3 else "peak"
NET = os.path.join(SIM, "olaya.net.xml")
RD = os.path.join(SIM, "routes"); os.makedirs(RD, exist_ok=True)
tag = f"{scen}_s{seed}_x{scale:g}"
net = sumolib.net.readNet(NET)
rng = random.Random(seed)

VTYPES = f'''    <vType id="car" vClass="passenger" length="4.7" minGap="2.5" accel="2.6" decel="4.5" sigma="0.5" speedDev="0.1" emissionClass="HBEFA4/PC_petrol_Euro-6d"/>
    <vType id="ev" vClass="passenger" length="4.7" minGap="2.5" accel="2.8" decel="4.5" sigma="0.5" speedDev="0.1" emissionClass="Energy/unknown" color="0,200,90">
        <param key="has.battery.device" value="true"/><param key="device.battery.capacity" value="64000"/>
        <param key="maximumBatteryCapacity" value="64000"/><param key="vehicleMass" value="1830"/><param key="constantPowerIntake" value="2600"/>
        <param key="airDragCoefficient" value="0.28"/><param key="frontSurfaceArea" value="2.4"/><param key="rollDragCoefficient" value="0.01"/>
        <param key="propulsionEfficiency" value="0.9"/><param key="recuperationEfficiency" value="0.7"/>
    </vType>
    <vType id="bus" vClass="bus" length="12" minGap="3" accel="1.2" decel="4" color="230,120,30" emissionClass="HBEFA4/UBus_Std_gt15-18t_Euro-VI_A-C"/>
    <vType id="emergency" vClass="emergency" length="6" accel="3" decel="5" speedFactor="1.3" guiShape="emergency" color="255,0,0">
        <param key="has.bluelight.device" value="true"/>
    </vType>
    <vType id="stopper" vClass="passenger" length="4.7" color="200,200,0" emissionClass="HBEFA4/PC_petrol_Euro-6d"/>
'''

# 1) background OD demand (randomTrips + duarouter), fringe-heavy to reproduce through traffic on the arterials
trips = os.path.join(RD, f"{tag}.trips.xml"); rou = os.path.join(RD, f"{tag}.bg.rou.xml")
period = 3600.0 / (BASE_VPH * scale)
cmd = [sys.executable, os.path.join(home, "tools", "randomTrips.py"), "-n", NET, "-o", trips, "-r", rou,
       "-b", "0", "-e", str(DEMAND_S), "-p", f"{period:.4f}", "--seed", str(seed), "--fringe-factor", "8",
       "--min-distance", "800", "--vehicle-class", "passenger", "--validate", "--remove-loops",
       "--trip-attributes", 'departLane="best" departSpeed="max"', "--prefix", "bg"]
r = subprocess.run(cmd, capture_output=True, text=True)
print("randomTrips rc", r.returncode, r.stderr[-400:])
veh = []
for v in ET.parse(rou).getroot().iter("vehicle"):
    v.set("type", "ev" if rng.random() < EV_SHARE else "car")
    veh.append(v)

# 2) buses: RCRC line 9 (Olaya St) both directions, stops snapped to the network
stops = [s for s in csv.DictReader(open(os.path.join(DATA, "saudi_open_data", "rcrc_bus_stops_olaya.csv"))) if s["bus_line"] == "9"]
add = ['<additional>']
bus_routes = {}
for d in ("1", "2"):
    seq = sorted([s for s in stops if s["direction"] == d], key=lambda s: int(s["stop_sequence"]))
    edges = []
    for s in seq:
        x, y = net.convertLonLat2XY(float(s["lon"]), float(s["lat"]))
        cands = [(l, dist) for l, dist in net.getNeighboringLanes(x, y, 40) if l.allows("bus") and l.getEdge().getFunction() != "internal"]
        if not cands: continue
        lane, _ = min(cands, key=lambda t: t[1])
        pos = lane.getClosestLanePosAndDist((x, y))[0]
        pos = min(max(pos, 15), lane.getLength() - 5)
        sid = f"bs9_{d}_{s['stop_code']}"
        add.append(f'  <busStop id="{sid}" lane="{lane.getID()}" startPos="{max(0, pos - 15):.1f}" endPos="{pos:.1f}" name="{s["stop_name"]}"/>')
        edges.append((lane.getEdge().getID(), sid))
    bus_routes[d] = edges
add.append('</additional>')
open(os.path.join(SIM, "bus.add.xml"), "w").write("\n".join(add))

def route_through(edge_ids):
    """shortest path through a sequence of edges"""
    path = []
    for a, c in zip(edge_ids[:-1], edge_ids[1:]):
        if a == c: continue
        p, _ = net.getShortestPath(net.getEdge(a), net.getEdge(c), vClass="bus")
        if p is None: return None
        seg = [e.getID() for e in p]
        path += seg if not path else seg[1:]
    return path

extra = []
for d, es in bus_routes.items():
    # drop stops whose order is inconsistent (no path); keep the longest feasible chain
    keep = [es[0]] if es else []
    for e in es[1:]:
        if route_through([keep[-1][0], e[0]]) is not None: keep.append(e)
    path = route_through([k[0] for k in keep]) if len(keep) > 1 else None
    if not path: print("bus dir", d, "no route"); continue
    stops_xml = "".join(f'<stop busStop="{sid}" duration="20"/>' for _, sid in keep)
    for k, t in enumerate(range(0, DEMAND_S, 480)):
        extra.append((t + int(d) * 60, f'<vehicle id="bus9_{d}_{k}" type="bus" depart="{t + int(d) * 60}" departLane="best"><route edges="{" ".join(path)}"/>{stops_xml}</vehicle>'))
    print("bus dir", d, "stops", len(keep), "route edges", len(path))

# 3) scenario-specific demand
olaya_edges = [e for e in net.getEdges() if "Olaya" in (e.getName() or "") and e.getLaneNumber() >= 2 and e.getFunction() != "internal"]
def near_edge(lon, lat):
    x, y = net.convertLonLat2XY(lon, lat)
    return min(olaya_edges, key=lambda e: min(math.hypot(px - x, py - y) for px, py in e.getShape()))
if scen == "metro":
    # curbside pick-up/drop-off pulse at the Line-1 stations under Olaya St (25-45 min)
    st = [s for s in csv.DictReader(open(os.path.join(DATA, "saudi_open_data", "rcrc_metro_stations_olaya.csv"))) if s["line"] == "Line1"]
    k = 0
    for s in st:
        e = near_edge(float(s["lon"]), float(s["lat"]))
        for t in range(1500, 2700, 24):
            fr = rng.choice(olaya_edges); 
            p, _ = net.getShortestPath(fr, e)
            if not p or len(p) < 2: continue
            pos = max(5.0, e.getLength() - 25.0)
            extra.append((t, f'<vehicle id="metro_{k}" type="stopper" depart="{t}" departLane="best"><route edges="{" ".join(x.getID() for x in p)}"/><stop lane="{e.getID()}_0" endPos="{pos:.1f}" duration="45" parking="false"/></vehicle>'))
            k += 1
    print("metro stoppers", k)
if scen == "emergency":
    a = near_edge(46.6720, 24.7216); z = near_edge(46.6915, 24.6810)
    for k, (s0, s1, t) in enumerate([(a, z, 1800), (z, a, 2700)]):
        p, _ = net.getShortestPath(s0, s1, vClass="emergency")
        if p: extra.append((t, f'<vehicle id="ambulance_{k}" type="emergency" depart="{t}" departLane="best"><route edges="{" ".join(x.getID() for x in p)}"/></vehicle>'))
    print("ambulances", sum(1 for e in extra if "ambulance" in e[1]))

out = os.path.join(RD, f"{tag}.rou.xml")
items = [(float(v.get("depart")), ET.tostring(v, encoding="unicode").strip()) for v in veh] + extra
items.sort(key=lambda t: t[0])
with open(out, "w") as f:
    f.write("<routes>\n" + VTYPES + "\n".join("    " + s for _, s in items) + "\n</routes>\n")
for p in (trips, rou):
    try: os.remove(p)
    except OSError: pass
print("wrote", out, len(items), "vehicles")

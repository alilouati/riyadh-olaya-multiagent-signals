"""sumo-gui screenshots of the Olaya model (views include views kft = King Fahd Rd x Tahliah St, kfu = King Fahd Rd x Al Urubah Rd, kfc = between them). Usage: 12_gui_screenshots.py <tag> <route-stem> <exaggeration> <crash 0/1> <t:view:zoom,...>
view = district | junction | crash | corridor. Vehicles coloured via TraCI: blue car, green EV, yellow bus, orange halting, red crash."""
import os, sys, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
home, b = find_sumo()
import traci, sumolib
tag, stem, ex, crash, spec = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4] == "1", sys.argv[5]
D = os.path.join(OUT, "gui_shots"); os.makedirs(D, exist_ok=True)
net_file = os.path.join(SIM, "olaya_actuated.net.xml"); net = sumolib.net.readNet(net_file)
vs = os.path.join(D, f"view_{tag}.xml")
open(vs, "w").write(f'<viewsettings><scheme name="olaya"><background backgroundColor="white" showGrid="0"/>'
                    f'<vehicles vehicleMode="0" vehicleQuality="2" vehicle_minSize="1.00" vehicle_exaggeration="{ex:.2f}"/></scheme><delay value="0"/></viewsettings>')
shots = {}
for it in spec.split(","):
    t, v, z = it.split(":"); shots.setdefault(int(t), []).append((v, float(z)))
end = max(shots) + 30
cmd = [b("sumo-gui"), "-n", net_file, "-r", os.path.join(SIM, "routes", stem + ".rou.xml"), "-a", os.path.join(SIM, "bus.add.xml"),
       "--seed", "1", "--time-to-teleport", "300", "--ignore-route-errors", "--no-step-log", "--no-warnings",
       "--start", "--quit-on-end", "--delay", "0", "--window-size", "1600,1000", "-g", vs, "--end", str(end)]
traci.start(cmd, label="g"); tc = traci.getConnection("g"); V = "View #0"
olaya = [e for e in net.getEdges() if "Olaya" in (e.getName() or "") and e.getLaneNumber() >= 3]
sb = [e for e in olaya if e.getShape()[-1][1] < e.getShape()[0][1]]
cx, cy = net.convertLonLat2XY(46.6820, 24.7000)
inc = min(sb or olaya, key=lambda e: min(math.hypot(px - cx, py - cy) for px, py in e.getShape()))
tmap = json.load(open(os.path.join(SIM, "tls_map.json")))
jt = next(m for m in tmap if m["tls"] and "Olaya" in m["main"] and "Urubah" in m["cross"])
jx, jy = net.getNode(jt["tls"]).getCoord() if jt["tls"] in {n.getID() for n in net.getNodes()} else (cx, cy)
def jxy(main, cross):
    m = next(m for m in tmap if m["tls"] and main in m["main"] and cross in m["cross"])
    return net.getNode(m["tls"]).getCoord()
kft = jxy("King Fahd", "Tahliah"); kfu = jxy("King Fahd", "Urubah")
(x0, y0), (x1, y1) = net.getBBoxXY()
def paint():
    for v in tc.vehicle.getIDList():
        t = tc.vehicle.getTypeID(v)
        c = (150, 0, 170, 255) if v.startswith("crash") else (220, 20, 40, 255) if tc.vehicle.getSpeed(v) < 0.5 else \
            (255, 200, 0, 255) if t.startswith("bus") else (0, 160, 80, 255) if t.startswith("ev") else (40, 90, 200, 255)
        tc.vehicle.setColor(v, c)
info = {"tag": tag, "route": stem}
while tc.simulation.getTime() < end:
    tc.simulationStep(); now = int(tc.simulation.getTime())
    if crash and now == 1500:
        for i in range(2):
            v = f"crash{i}"; tc.route.add(f"r_{v}", [inc.getID()])
            tc.vehicle.add(v, f"r_{v}", typeID="car", departPos=str(inc.getLength() * 0.5), departLane=str(i))
            tc.vehicle.setStop(v, inc.getID(), pos=inc.getLength() * 0.5 + 5, laneIndex=i, duration=900)
    if now in shots:
        for view, z in shots[now]:
            x, y = {"district": ((x0 + x1) / 2, (y0 + y1) / 2), "junction": (jx, jy), "corridor": (cx, cy), "kft": kft, "kfu": kfu,
                      "kfc": ((kft[0] + kfu[0]) / 2, (kft[1] + kfu[1]) / 2)}.get(view) or tc.vehicle.getPosition("crash0")
            paint(); tc.gui.setOffset(V, x, y); tc.gui.setZoom(V, z); tc.simulationStep()
            f = f"{tag}_{view}_t{now}.png"; tc.gui.screenshot(V, os.path.join(D, f))
            info[f] = {"vehicles": tc.vehicle.getIDCount(), "halting": sum(tc.vehicle.getSpeed(v) < 0.5 for v in tc.vehicle.getIDList())}
        tc.simulationStep()
tc.close(); json.dump(info, open(os.path.join(D, f"info_{tag}.json"), "w"), indent=1); print(info)

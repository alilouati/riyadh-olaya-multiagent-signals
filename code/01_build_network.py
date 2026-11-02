"""Build the SUMO network of the Olaya district from OpenStreetMap and map RCRC signalised intersections
to SUMO traffic lights. Writes sim/olaya.net.xml, sim/tls_map.json, outputs/network_summary.json."""
import os, csv, json, math, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
home, b = find_sumo()
import sumolib

osm = os.path.join(DATA, "osm", "olaya_major_roads_rcrc.osm")
net = os.path.join(SIM, "olaya.net.xml")
for pj in (os.path.join(home, "..", "proj"), os.path.join(home, "data", "proj"), "/opt/homebrew/share/proj"):
    if os.path.isfile(os.path.join(pj, "proj.db")):
        os.environ["PROJ_DATA"] = os.environ["PROJ_LIB"] = os.path.abspath(pj); break
print("PROJ", os.environ.get("PROJ_DATA"))
cmd = [b("netconvert"), "--osm-files", osm, "-o", net,
       "--keep-edges.in-geo-boundary", "46.652,24.672,46.708,24.728", "--geometry.remove", "--ramps.guess", "--junctions.join", "--junctions.join-dist", "25",
       "--tls.guess-signals", "--tls.guess-signals.dist", "30", "--tls.join", "--tls.join-dist", "30",
       "--tls.discard-simple", "--tls.default-type", "static", "--tls.cycle.time", "100",
       "--tls.yellow.time", str(YELLOW_S), "--tls.allred.time", str(ALL_RED_S), "--tls.left-green.time", "8",
       "--edges.join", "--remove-edges.isolated", "--keep-edges.by-vclass", "passenger",
       "--output.street-names", "--output.original-names", "--default.lanewidth", "3.5",
       "--no-turnarounds.except-deadend", "--offset.disable-normalization", "false",
       "--osm.elevation", "false", "--junctions.corner-detail", "5", "--no-warnings"]
r = subprocess.run(cmd, capture_output=True, text=True)
print("netconvert rc", r.returncode, r.stderr[-1500:])
# same network with SUMO's gap-based actuated control (baseline)
r2 = subprocess.run([b("netconvert"), "-s", net, "-o", os.path.join(SIM, "olaya_actuated.net.xml"),
                     "--tls.rebuild", "--tls.default-type", "actuated", "--no-warnings"], capture_output=True, text=True)
print("actuated net rc", r2.returncode, r2.stderr[-500:])
N = sumolib.net.readNet(net, withPrograms=True)
tls = N.getTrafficLights()
rc = list(csv.DictReader(open(os.path.join(DATA, "saudi_open_data", "rcrc_intersections_olaya.csv"))))
cent = {}
for t in tls:
    xs = [c[0].getEdge().getToNode().getCoord() for c in t.getConnections()]
    cx = sum(p[0] for p in xs) / len(xs); cy = sum(p[1] for p in xs) / len(xs)
    lon, lat = N.convertXY2LonLat(cx, cy)
    cent[t.getID()] = (cx, cy, lon, lat, len(t.getConnections()), len(t.getPrograms()["0"].getPhases()) if "0" in t.getPrograms() else 0)
mapping = []
for p in rc:
    x, y = N.convertLonLat2XY(float(p["lon"]), float(p["lat"]))
    best = min(cent.items(), key=lambda kv: math.hypot(kv[1][0] - x, kv[1][1] - y))
    d = math.hypot(best[1][0] - x, best[1][1] - y)
    mapping.append({"rcrc": p["code"], "main": p["main_street"], "cross": p["cross_street"], "tls": best[0] if d < 80 else None,
                    "dist_m": round(d, 1), "links": best[1][4], "phases": best[1][5]})
jdump(mapping, os.path.join(SIM, "tls_map.json"))
jdump({"edges": len(N.getEdges()), "nodes": len(N.getNodes()), "tls": len(tls),
       "tls_info": {k: {"lon": v[2], "lat": v[3], "links": v[4], "phases": v[5]} for k, v in cent.items()},
       "bbox": N.getBoundary(), "matched_rcrc": sum(1 for m in mapping if m["tls"])}, os.path.join(OUT, "network_summary.json"))
print("edges", len(N.getEdges()), "tls", len(tls), "matched", sum(1 for m in mapping if m["tls"]), "of", len(mapping))
for m in mapping:
    print(m)

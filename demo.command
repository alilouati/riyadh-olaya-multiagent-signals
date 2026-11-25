#!/bin/bash
# Live sumo-gui demo of the Olaya district model (31 signalised junctions, Riyadh).
# Double-click this file in Finder, or run:  bash demo.command
# Demo runs are saved under code/outputs_v2/runs/*_gui and code/outputs_v2/gui_runs.csv,
# so they never change the campaign results.
cd "$(dirname "$0")/code"
export SUMO_HOME="${SUMO_HOME:-/Library/Frameworks/EclipseSUMO.framework/Versions/Current/EclipseSUMO/share/sumo}"
python3 -c "import numpy, pyproj" 2>/dev/null || python3 -m pip install --user numpy pyproj  # pyproj: SUMO needs it to place bus stops and stations from lon/lat

echo "Olaya district demo (31 junctions, 75 simulated minutes; red = stopped, blue = car, green = EV, purple = bus)"
echo "  1) Average demand, actuated signals (today's programs)          - SUMO + Python"
echo "  2) Evening rush (1.8 x demand), actuated signals                - SUMO + Python"
echo "  3) Crash on Olaya St (2 of 3 lanes closed, min 25-40), actuated  - SUMO + Python"
echo "  4) Crash on Olaya St, max-pressure supervisor                   - SUMO + Python"
echo "  5) Crash on Olaya St, LLM agents + safety envelope              - also needs Ollama with llama3.2"
echo "  6) Crash on Olaya St, multi-agent RL (PPO, trained policy)      - SUMO + Python"
read -r -p "Choose 1-6 [3]: " choice
case "${choice:-3}" in
  1) args="peak actuated 1 0.9" ;;
  2) args="peak actuated 1 1.8" ;;
  3) args="incident actuated 1 0.9" ;;
  4) args="incident maxpressure 1 0.9" ;;
  5) if ! curl -s http://localhost:11434/api/tags >/dev/null; then
       echo "Ollama is not running. Start the Ollama app, run 'ollama pull llama3.2', then try again."; exit 1; fi
     args="incident agentic 1 0.9" ;;
  6) args="incident marl120 1 0.9" ;;
  *) echo "Unknown choice"; exit 1 ;;
esac
echo "Starting: python3 03_run_v2.py $args  (the first run of a scenario builds its routes, about a minute)"
DEMO=1 GUI_ZOOM="${GUI_ZOOM:-250}" python3 03_run_v2.py $args

# Olaya district: language-model agents vs. multi-agent RL for network signal supervision (SUMO)

Code, network, trained policies and results of a simulation campaign on the **31 actuated signals of the
Olaya district, Riyadh** (SUMO 1.23.1 + TraCI). Five supervisors adjust the maximum greens of the junctions'
vehicle-actuated programs on the same bounded interface:

| Controller tag | Supervisor |
|---|---|
| `fixed`, `actuated`, `delaybased`, `maxpressure` | classical baselines (actuated = default programs) |
| `marl120`, `marl30` | parameter-shared PPO, decision every 120 s / 30 s, trained 400 episodes (seeds 101–199) |
| `rule_twin` | rule-based agents (weights from relative queues) inside the safety envelope |
| `agentic` | LLM junction agents + coordinator (Llama 3.2 3B via Ollama) inside the safety envelope |
| `llm_naive` | LLM agents without the envelope |
| `agentic_notwin/noverify/nocoord/nomemory/noschema/twinsel` | envelope variants (one layer removed / look-ahead selection) |

Safety envelope: JSON schema per junction → admissibility checker (cited evidence must match detector data) →
120-s look-ahead in a cloned SUMO instance (`saveState`/`loadState`) → execution by the actuated program.

## Quick demo (watch the district in sumo-gui)
Requirements: SUMO 1.23 and Python 3 with numpy and pyproj (installed by the demo if missing); option 5 also needs Ollama with `ollama pull llama3.2`.

Double-click `demo.command` (in this folder) in Finder, or run `bash demo.command`, and choose:

| Option | Scenario | Supervisor |
|---|---|---|
| 1 | Average demand | actuated signals (today's programs) |
| 2 | Evening rush (1.8 x demand) | actuated signals |
| 3 | Crash on Olaya St (2 of 3 lanes closed, minutes 25-40) | actuated signals |
| 4 | Crash on Olaya St | max-pressure |
| 5 | Crash on Olaya St | LLM junction agents + coordinator inside the safety envelope |
| 6 | Crash on Olaya St | multi-agent RL (trained PPO policy) |

Vehicles are coloured by state: red = stopped, blue = car, green = EV, purple = bus. Pan and zoom freely, and use
the *Delay* box in the toolbar to change the speed. The first run of a scenario builds its routes (about a minute).
By hand: `cd code && DEMO=1 python3 03_run_v2.py incident agentic 1 0.9` (`DEMO_DELAY`, `GUI_ZOOM`, `GUI_LON`,
`GUI_LAT` adjust speed and view). Demo runs are saved as `*_gui` runs and in `gui_runs.csv`, never in `summary.csv`.

## Layout
```
code/        simulation, agents, MARL training, job runner (run from this folder)
  sim/       SUMO networks (actuated, delay-based), bus stops, junction map (tls_map.json)
  policies/  trained PPO policies (marl120, marl30) with training curves and metadata
  data/      OpenStreetMap extract and Royal Commission for Riyadh City open data (signals, bus stops, metro stations)
analysis/    analysis scripts producing tables and figures from the results
results/     run summaries and derived tables; runs.tar.gz = per-run summary, minute time series, decision logs
  campaign_v1/  earlier campaign (free-text LLM agents, organisational variants): summary_v1.csv, runs_v1.zip
  network/      demand calibration, network summary, tool versions
screenshots/ sumo-gui screenshots (crash site, Olaya St x Al Urubah Rd in the rush, King Fahd Rd x Tahliah St)
```

## Campaigns
- **Version 2 (main):** `03_run_v2.py` + `agents_v2.py` (schema-constrained output, fault injection, PPO baselines);
  analysis scripts `06`–`10` in `analysis/`; results in `results/`.
- **Version 1 (earlier):** `03_run.py` + `agents.py` (free-text JSON output; centralised and hierarchical coordination,
  institutional ablations); analysis `05_analyse_v1.py`, `09_analyse_v1.py`, `10_paired_v1.py`; results in `results/campaign_v1/`.

## Experiments (version 2)
- Scenarios: average demand (scale 0.9), evening rush (1.8), crash (2 of 3 lanes of Olaya St, min 25–40),
  metro-station surge (min 25–45), two ambulances; demand sweep 0.6–1.8.
- Seeds: 1–10 at average demand and in the crash (rule agents 1–9; seed 10 fails reproducibly in the look-ahead's
  second SUMO instance), 1–5 elsewhere, 1–3 for sweep, variants, faults and the second model (qwen2.5:7b).
- Fault injection: `FAULT=0.3 FAULT_KIND=halluc|harmful`.
- 378 unique run configurations (`results/summary_clean.csv`, deduplicated keeping the last rerun).

## Reproduce
```bash
cd code
python 01_build_network.py && python 01b_build_delaybased.py       # network from OSM + open signal register
python 02_demand.py 0.9 1 peak                                       # routes: scale, seed, scenario
python rl_train.py 120 400 marl120                                   # PPO policy (optional; trained policies included)
python 03_run_v2.py peak agentic 1 0.9                               # scenario controller seed scale
# scenarios: peak | incident | metro | emergency ; controllers as in the table above
python ../analysis/08_numbers_tables.py outputs_v2 <out_dir>
python ../analysis/10_operational_lenses.py <results_dir> <out_dir> sim/olaya_actuated.net.xml sim/tls_map.json
```
`runner.py` executes a job queue (`jobs/queue.txt`, one command per line) with two workers.
LLM agents require a local Ollama server (`OLLAMA_URL`, `LLM_MODEL`); runs used temperature 0, seed 7, context 4096.

## Key metrics in `summary_clean.csv`
`mean_delay_s` (served vehicles), `total_delay_s` (incl. insertion delay and unfinished vehicles), `unfinished`,
`pending_end`, `ambulance_travel_s`, `bus_delay_s`, `ev_wh_per_km`, `llm_calls`, `verify_reject/pass`,
`twin_evals/rejected`, `schema_fallbacks`, `wall_s`.

## Hardware
MacBook Pro M2 Pro, 16 GB; two runs in parallel; ~25 min wall time per LLM-agent run of 75 simulated minutes.

## Author and funding
Ali Louati, Department of Information Systems, College of Computer Engineering and Sciences,
Prince Sattam bin Abdulaziz University. Funded by Prince Sattam bin Abdulaziz University, project PSAU/2025/01/44926.

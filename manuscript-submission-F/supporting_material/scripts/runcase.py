"""Run graph_inf_v16.1 unchanged for one sensitivity case; dumps the plot tabs as JSON for PNG export."""
import sys, json, dataclasses
import ginf as gi
name, seed = sys.argv[1], int(sys.argv[2]); params = json.loads(sys.argv[3])
gi.SEED = seed
gi.RESULTS_DIRNAME = f"results_{name}"
defaults = {**{f.name: f.default for f in dataclasses.fields(gi.SimulationConfig)}, **params}
_orig_cfg = gi.SimulationConfig
gi.SimulationConfig = lambda: _orig_cfg(**defaults)
_orig_wip = gi.write_interactive_page
def wip(path, title, tabs, meta, plotly_js):
    _orig_wip(path, title, tabs, meta, plotly_js)
    path.with_suffix(".tabs.json").write_text(json.dumps({"tabs": tabs, "meta": meta}))
gi.write_interactive_page = wip
gi.main()

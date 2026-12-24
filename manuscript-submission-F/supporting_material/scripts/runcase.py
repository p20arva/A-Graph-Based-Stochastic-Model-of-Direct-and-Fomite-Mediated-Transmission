"""Run graph_inf_v16.1 unchanged for one case of the manuscript, with its original base seed.

    python runcase.py                      lists the cases
    python runcase.py primary_1            runs one case; output in <repository>/results/primary_1/
    python runcase.py sa_reference --tabs  also dumps the plot tabs as JSON (for export_png.py)

Only the parameters, the number of runs per schedule and the seed are set here.
"""
import argparse, dataclasses, json
from ginf import gi, ROOT

PRIMARY = dict(p_direct=0.015, p_touch=0.30, p_transmit=0.20, p_subject_subject_edge=0.10, p_subject_object_edge=0.30)
REFERENCE = dict(p_direct=0.012, p_touch=0.50, p_transmit=0.05, p_subject_subject_edge=0.10, p_subject_object_edge=0.25)

# case: (base seed, runs per schedule, parameters)
CASES = {
    "primary_1": (7756992694995773642, 10, PRIMARY),
    "primary_2": (3565143919005289222, 10, PRIMARY),
    "primary_3": (8990641416142440216, 10, PRIMARY),
    "primary_4": (5865525741096261758, 10, PRIMARY),
    "primary_5": (4543267125419756560, 10, PRIMARY),
    "sa_reference": (7376067750140328690, 1000, REFERENCE),
    "sa_2x_p_direct": (1227741677178305165, 1000, {**REFERENCE, "p_direct": 0.024}),
    "sa_2x_p_touch": (6750102009009401270, 1000, {**REFERENCE, "p_touch": 1.0}),
    "sa_2x_p_transmit": (8914549534583896569, 1000, {**REFERENCE, "p_transmit": 0.10}),
    "sa_2x_p_ss": (3282625613529610712, 1000, {**REFERENCE, "p_subject_subject_edge": 0.20}),
    "sa_2x_p_so": (3045504031510888733, 1000, {**REFERENCE, "p_subject_object_edge": 0.50}),
}


def run(name, tabs=False):
    seed, replicates, params = CASES[name]
    gi.SEED = seed
    gi.REPLICATES = replicates
    gi.RESULTS_DIRNAME = str(ROOT / "results" / name)
    config_class = gi.SimulationConfig
    gi.SimulationConfig = lambda: dataclasses.replace(config_class(), **params)
    if tabs:
        write_page = gi.write_interactive_page

        def write_page_and_tabs(path, title, tab_list, meta, plotly_js):
            write_page(path, title, tab_list, meta, plotly_js)
            path.with_suffix(".tabs.json").write_text(json.dumps({"tabs": tab_list, "meta": meta}))
        gi.write_interactive_page = write_page_and_tabs
    return gi.run_v16_1()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case", nargs="?", choices=list(CASES))
    ap.add_argument("--tabs", action="store_true")
    a = ap.parse_args()
    if a.case:
        run(a.case, a.tabs)
    else:
        for k, (s, r, p) in CASES.items():
            print(f"{k:<18} seed {s}  runs {r:>4}  {p}")

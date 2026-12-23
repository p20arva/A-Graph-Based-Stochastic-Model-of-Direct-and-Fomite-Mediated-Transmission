"""Re-create the viewer's 'camera' PNG export (light theme, 1920x1080) from the tabs dumped by runcase.py."""
import json, sys, copy
from pathlib import Path
import plotly.graph_objects as go
LIGHT = dict(paper="#ffffff", font="#222428", grid="#e6e8ec", zero="#c9ccd2")
def merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict): merge(a[k], v)
        else: a[k] = v
    return a
def export(tabs_json, tab_id, out):
    d = json.loads(Path(tabs_json).read_text()); tab = [t for t in d["tabs"] if t["id"] == tab_id][0]
    c = LIGHT
    lay = {"title": {"text": tab["title"] + "<br><sup>" + tab["subtitle"] + "</sup>", "x": 0.01, "xanchor": "left", "font": {"size": 24}},
           "xaxis": {"title": {"text": tab.get("xtitle", "Day")}, "autorange": True, "showline": True, "gridcolor": c["grid"], "zerolinecolor": c["zero"], "linecolor": c["zero"]},
           "yaxis": {"title": {"text": tab["ytitle"]}, "autorange": True, "rangemode": "tozero", "showline": True, "gridcolor": c["grid"], "zerolinecolor": c["zero"], "linecolor": c["zero"]},
           "hovermode": "x unified", "paper_bgcolor": c["paper"], "plot_bgcolor": c["paper"], "font": {"color": c["font"], "size": 18}}
    merge(lay, copy.deepcopy(tab.get("layout", {})))
    lay.update(showlegend=True, legend=dict(x=0.995, y=0.99, xanchor="right", yanchor="top", bgcolor="rgba(255,255,255,0.88)", bordercolor=c["grid"], borderwidth=1),
               margin=dict(l=100, r=30, t=90, b=80), width=1920, height=1080)
    fig = go.Figure(data=tab["traces"], layout=lay)
    fig.write_image(out, width=1920, height=1080)
if __name__ == "__main__":
    export(*sys.argv[1:4])

#!/usr/bin/env python3
"""Figures A1(a,b), A2 and A3 of the arXiv addendum, drawn from the CSVs in ../fig*/data/ (no GPU needed).
Plotly, styled like the paper's figures. Writes A1a_admission, A1b_admitted, A2_release, A3_capacity as .png and .pdf here.
Asserts every number the addendum text quotes."""
import csv, os
from collections import defaultdict
import plotly.graph_objects as go
from plotly.subplots import make_subplots

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = HERE
DATA = {"admission.csv": "fig1_admission", "release.csv": "fig2_release", "capacity.csv": "fig3_capacity"}
NOW = 2000  # admitted-at-once cutoff (cycles); split() checks it sits in the gap
SLOTS = 256
BLUE, RED, GRAY, LIGHT, INK = "#636EFA", "#EF553B", "#9a9a9a", "#d0d0d0", "#2a3f5f"
FONT = dict(family="Liberation Sans, Arial", size=24, color=INK)
AX = dict(showline=True, linecolor="black", linewidth=1, ticks="", gridcolor="#d9d9d9", zeroline=False)
LEGEND = dict(bordercolor="black", borderwidth=2, bgcolor="white", font=dict(size=24))

def rows(name):
    return list(csv.DictReader(open(os.path.join(HERE, "..", DATA[name], "data", name))))

def split(vals):
    now, later = [v for v in vals if v <= NOW], [v for v in vals if v > NOW]
    assert not now or not later or max(now) < 1000 < 25000 < min(later), \
        f"cutoff assumption: immediate <1k and waiting >25k, got max now {max(now)} min later {min(later)}"
    return now, later

def base(fig, w, h, **kw):
    fig.update_layout(template="none", font=FONT, width=w, height=h, plot_bgcolor="white", paper_bgcolor="white", **kw)
    fig.update_xaxes(**AX); fig.update_yaxes(**AX)

def save(fig, name):
    for ext, scale in (("pdf", 1), ("png", 2)):
        fig.write_image(os.path.join(OUT, f"{name}.{ext}"), width=fig.layout.width, height=fig.layout.height, scale=scale)

def kticks(top, step):
    v = list(range(0, top + 1, step)); return dict(tickvals=v, ticktext=["0"] + [f"{x // 1000}k" for x in v[1:]])

def legend_keys(fig, items):
    for name, col in items:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=name, marker=dict(color=col, size=14, symbol="square")))

# A1: admission vs active lanes
adm = defaultdict(lambda: defaultdict(list))
for r in rows("admission.csv"): adm[r["variant"]][int(r["lanes"])].append(int(r["st0"]))
for var in ("identical", "tilt"):
    for n, v in adm[var].items():
        assert len(v) == 32, f"A1 {var} lanes={n}: expected 32 warps, got {len(v)}"
        got, want = len(split(v)[0]), min(32, SLOTS // n)
        assert got == want, f"A1 {var} lanes={n}: admitted at once expected min(32,256//n)={want}, got {got}"
BATCH_GAP = 8000  # admissions closer than this are one batch; checked below

def batches(vals):
    v = sorted(vals); out = [[v[0]]]
    for a, b in zip(v, v[1:]):
        assert b - a < 4000 or b - a > 12000, f"A1 batch split: gap {b - a} cycles is ambiguous (expected <4k or >12k)"
        (out[-1].append(b) if b - a < BATCH_GAP else out.append([b]))
    return out

BCOL = [BLUE, RED, "#00CC96", "#AB63FA"]
L = sorted(adm["identical"]); W = 0.8; bx = defaultdict(list); by = defaultdict(list); groups = []  # [nbatches, j0, j1, ymax]
for j, n in enumerate(L):
    bs = batches(adm["identical"][n]); k = 0
    assert len(bs) <= len(BCOL), f"A1 lanes={n}: {len(bs)} batches, only {len(BCOL)} colors"
    assert len(bs[0]) == min(32, SLOTS // n), f"A1 lanes={n}: first batch {len(bs[0])} != min(32,256//n)"
    for b, grp in enumerate(bs):
        x = [j - W / 2 + W * (k + i + 0.5) / 32 for i in range(len(grp))]; k += len(grp)
        bx[b] += x; by[b] += grp
    if groups and groups[-1][0] == len(bs): groups[-1][2:] = [j, max(groups[-1][3], max(bs[-1]))]
    else: groups.append([len(bs), j, j, max(bs[-1])])
assert [g[0] for g in groups] == [1, 2, 3, 4], f"A1: expected column groups of 1,2,3,4 batches in lane order, got {[g[0] for g in groups]}"
fig = go.Figure()
for b in sorted(bx):
    fig.add_trace(go.Scatter(x=bx[b], y=by[b], mode="markers", name=f"Batch {b + 1}", marker=dict(color=BCOL[b], size=5)))
XAX = dict(tickvals=list(range(0, len(L), 2)), ticktext=[str(n) for n in L[::2]], range=[-0.6, len(L) - 0.4], showgrid=False,
           title=dict(text="Active lanes per warp", standoff=10))
LEG1 = dict(**{**LEGEND, "font": dict(size=21), "borderwidth": 0}, x=0.5, y=1.01, xanchor="center", yanchor="bottom", orientation="h", itemwidth=30)
base(fig, 700, 330, margin=dict(l=105, r=10, t=55, b=90), showlegend=True, legend=LEG1)
fig.update_xaxes(**XAX)
fig.update_yaxes(**kticks(60000, 20000), range=[-2500, 70000], title="Admission time (cycles)")
save(fig, "A1a_admission")

# A1(b): warps admitted at once (bars); asserted equal to the per-ray model
first = [len(batches(adm["identical"][n])[0]) for n in L]; per_ray = [min(32, SLOTS // n) for n in L]; per_warp = SLOTS // 32
assert first == per_ray, f"A1(b): measured first batch {first} != per-ray model {per_ray}"
fig = go.Figure()
fig.add_trace(go.Bar(x=list(range(len(L))), y=first, name="Measured", marker_color=BLUE, width=0.7))
base(fig, 700, 320, margin=dict(l=105, r=10, t=15, b=90), showlegend=False)
fig.update_xaxes(**XAX)
fig.update_yaxes(tickvals=[0, 8, 16, 24, 32], range=[0, 35], title=dict(text="Warps admitted", standoff=12))
save(fig, "A1b_admitted")

# A2: release timeline
R = defaultdict(dict)
for r in rows("release.csv"): R[r["variant"]][int(r["warp"])] = {k: int(v) for k, v in r.items() if k != "variant"}
s4, ct = R["short4"], R["control"]
assert s4[8]["st0"] < min(s4[w]["ld1"] for w in range(8)), "A2: warp 8 must be admitted before any long walk finishes"
assert ct[8]["st0"] > max(ct[w]["ld1"] for w in range(8)) and ct[8]["st0"] < min(ct[w]["end"] for w in range(8)), \
    "A2 control: warp 8 admitted after all walks (ld1) but before any warp 0-7 end"
assert s4[8]["end"] < min(s4[w]["end"] for w in range(8)), "A2 (b): warp 8 must finish before every warp admitted ahead of it"
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                    subplot_titles=("(a) Warps 0-7: 32 long rays", "(b) Warps 0-7: 28 long + 4 short rays"))
for i, var in enumerate(("control", "short4"), 1):
    ws = sorted(R[var]); lab = [f"w{w}" for w in ws]
    fig.add_trace(go.Bar(orientation="h", y=lab, x=[R[var][w]["st0"] - R[var][w]["start"] for w in ws], base=[R[var][w]["start"] for w in ws],
                         marker_color=LIGHT, width=0.3, showlegend=False), row=i, col=1)
    fig.add_trace(go.Bar(orientation="h", y=lab, x=[R[var][w]["end"] - R[var][w]["st0"] for w in ws], base=[R[var][w]["st0"] for w in ws],
                         marker_color=[RED if w == 8 else BLUE for w in ws], width=0.7, showlegend=False), row=i, col=1)
legend_keys(fig, (("Waiting", LIGHT), ("Warps 0-7", BLUE), ("Warp 8", RED)))
base(fig, 700, 500, barmode="overlay", margin=dict(l=80, r=20, t=75, b=75), showlegend=True,
     legend=dict(**LEGEND, orientation="h", x=0.5, xanchor="center", y=1.09, yanchor="bottom"))
fig.update_annotations(selector=dict(text="(a) Warps 0-7: 32 long rays"), font=dict(size=21), x=0, xanchor="left")
fig.update_annotations(selector=dict(text="(b) Warps 0-7: 28 long + 4 short rays"), font=dict(size=21), x=0, xanchor="left")
fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(size=17), tickmode="array", tickvals=[f"w{w}" for w in range(9)])
fig.update_xaxes(**kticks(30000, 5000), range=[0, 31000])
fig.update_xaxes(title=dict(text="Time (cycles)", standoff=8), row=2, col=1)
save(fig, "A2_release")

# A3: capacity scope
cap = defaultdict(list); order = []
for r in rows("capacity.csv"):
    cap[(r["config"], int(r["sm"]))].append(int(r["st0"])); order += [r["config"]] if r["config"] not in order else []
EXPECT = {"diff_8+8": (8, 8), "same_4+4": (4, 4), "same_4+8": (4, 4), "same_8+8": (5, 3)}
for c, want in EXPECT.items():
    got = tuple(len(split(cap[(c, sm)])[0]) for sm in sorted(sm for (cc, sm) in cap if cc == c))
    assert got == want, f"A3 {c}: admitted at once expected {want}, got {got}"
TITLE = {"diff_8+8": "Diff. TPC<br>8+8", "same_4+4": "Same TPC<br>4+4", "same_4+8": "Same TPC<br>4+8", "same_8+8": "Same TPC<br>8+8"}
Wd = 0.7; x = 0; tv, tt = [], []; xs = {True: [], False: []}; ys = {True: [], False: []}; heads = []
for c in order:
    x0 = x
    for sm in sorted(sm for (cc, sm) in cap if cc == c):
        now, later = split(sorted(cap[(c, sm)]))
        for k, v in enumerate(now + later):
            xs[v <= NOW].append(x - Wd / 2 + Wd * (k + 0.5) / 8); ys[v <= NOW].append(v)
        tv.append(x); tt.append(f"SM{sm}<br><span style='color:{BLUE}'><b>{len(now)}/{len(now) + len(later)}</b></span>"); x += 1
    heads.append(((x0 + x - 1) / 2, TITLE[c])); x += 0.5
seps = [hx for hx in [(heads[i][0] + heads[i + 1][0]) / 2 for i in range(len(heads) - 1)]]  # midway between groups
fig = go.Figure()
fig.add_trace(go.Scatter(x=xs[True], y=ys[True], mode="markers", name="Admitted at once", marker=dict(color=BLUE, size=10)))
fig.add_trace(go.Scatter(x=xs[False], y=ys[False], mode="markers", name="Waited for slots", marker=dict(color=GRAY, size=10)))
for hx, t in heads:  # bold group titles above the plot, as in the paper's grouped figures
    fig.add_annotation(text=f"<b>{t}</b>", x=hx, xref="x", y=1.02, yref="paper", yanchor="bottom", showarrow=False, font=dict(size=20))
for sx in seps:  # solid separators between groups
    fig.add_shape(type="line", x0=sx, x1=sx, xref="x", y0=0, y1=1, yref="paper", line=dict(color="black", width=2))
base(fig, 700, 340, margin=dict(l=95, r=10, t=80, b=95), showlegend=False)
fig.update_xaxes(tickvals=tv, ticktext=tt, range=[-0.6, x - 0.9], showgrid=False, tickfont=dict(size=20))
fig.update_yaxes(**kticks(30000, 10000), range=[-2000, 32000], title="Admission time (cycles)")
save(fig, "A3_capacity")
print("wrote A1a_admission, A1b_admitted, A2_release, A3_capacity (.png, .pdf); all assertions passed")

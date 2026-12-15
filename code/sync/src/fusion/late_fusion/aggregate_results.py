"""Provenance ledger for the late_fusion DETECTION results.

Every detection number in README.md is read back from a cached result JSON
(`eval_artifacts/results/*.json`, written by `evaluate.py l2`). This script reconstructs each
README table *directly from those JSONs*, so each cell is traceable to (a) the JSON it comes from
and (b) the `proposals_*.pkl` + command that regenerates it. It also diffs the reconstructed value
against the literal currently printed in the README and reports any DRIFT (a number no JSON backs).

    python aggregate_results.py            # print the reproduced tables + provenance + drift report
    python aggregate_results.py --md       # emit a markdown ledger block (paste under a README section)

No recompute happens here (reads stored JSONs). To regenerate a JSON end-to-end:
    python precompute_proposals.py --dataset <ds> --detectors <ckpt> --camera <ckpt> \
           --out proposals_<X>.pkl --backend detr     # [env LF_CAM_EMIT / LF_VOXEL_* / LF_RADAR_PTS]
    python evaluate.py l2 0 --proposals proposals_<X>.pkl [--eval-split train]

Decode suffix convention in the stems below (set at precompute, stored in the pkl's `decode`):
    _fulldec  camera EMIT=0.05  (whole PR curve; the v-ev yardstick)
    _lowdec   camera EMIT=0.50  (operating point; the tr/a-ev cells)
    _trainsplit   evaluated in-sample on the TRAIN frames (`--eval-split train`)
Night rows are 6-fold window-CV: the cell is the MEAN over fold0..5 JSONs (±std reported).
"""
import os, sys, json, glob, pickle

HERE = os.path.dirname(os.path.abspath(__file__))
RES  = os.path.join(HERE, "eval_artifacts", "results")
PROP = os.path.join(HERE, "eval_artifacts", "proposals")
MODKEY = {"cam": "cam-only", "lidar": "lidar-only", "radar": "radar-only",
          "equal": "equal-fusion", "learned": "learned-fusion"}

# ---- JSON readers -------------------------------------------------------------------------------
def _load(stem):
    p = os.path.join(RES, stem + ".json")
    if not os.path.exists(p): return None
    return json.load(open(p))["detection"]

def cell(stem, mod, field="AP"):
    """One scalar from one JSON: detection[mod][field] (field in AP/mAP/ate/ase or aps index 0..3)."""
    d = _load(stem)
    if d is None: return None
    m = d.get(MODKEY[mod])
    if m is None: return None
    if isinstance(field, int): return m["aps"][field]
    return m.get(field)

def cvmean(stems, mod, field="AP"):
    """Mean (and std) over a fold set of the same scalar -- the night 6-fold CV aggregation."""
    vals = [cell(s, mod, field) for s in stems]
    vals = [v for v in vals if v is not None]
    if not vals: return None, None, 0
    n = len(vals); mu = sum(vals) / n
    sd = (sum((v - mu) ** 2 for v in vals) / n) ** 0.5
    return mu, sd, n

def r2(x): return None if x is None else round(float(x), 2)

# ---- provenance: the pkl + command behind a result stem ----------------------------------------
def provenance(stem):
    base = stem
    split = "test"
    if base.endswith("_trainsplit"): base = base[:-len("_trainsplit")]; split = "train"
    # decode suffixes are NOT part of the pkl name -- they map to a precompute env, pkl base drops them
    decode = None
    for suf, emit in (("_lowdec", "LF_CAM_EMIT=0.50"), ("_fulldec", "LF_CAM_EMIT=0.05")):
        if base.endswith(suf): decode = emit; base = base[:-len(suf)]; break
    pkl_stem = base.replace("results", "proposals", 1)
    pkl_path = os.path.join(PROP, pkl_stem + ".pkl")
    have = os.path.exists(pkl_path)
    meta = {}
    if have:
        try:
            p = pickle.load(open(pkl_path, "rb"))
            meta = dict(dataset=p.get("dataset"), backend=p.get("backend"),
                        nframes=len(p["frames"]), ntrain=len(p.get("train_pids") or []),
                        decode=p.get("decode"))
        except Exception as e:
            meta = {"err": str(e)}
    ev = f"evaluate.py l2 0 --proposals {pkl_stem}.pkl" + ("" if split == "test" else " --eval-split train")
    return dict(pkl=pkl_stem + ".pkl", have=have, split=split, decode_env=decode, ev=ev, meta=meta)

# =================================================================================================
# MANIFEST -- each README detection table, mapped cell -> (json stem, modality).  README literals
# are the values currently printed in README.md (so we can flag drift).  fusion = learned unless noted.
# =================================================================================================
# Table A -- 4-column training-recipe comparison (README "Training-recipe comparison").  fusion=learned.
RECIPES = {
    "1 Verified":      {"tr": "results_verified_trained_lowdec_trainsplit", "v-ev": "results_verified_trained_fulldec"},
    "2 Auto@verified": {"tr": "results_verified_auto_lowdec_trainsplit", "a-ev": "results_verified_auto", "v-ev": "results_verified_fromauto_fulldec"},
    "3 Bench-mixed":   {"tr": "results_bench_mixed_train_lowdec_trainsplit", "a-ev": "results_bench_mixed_val_lowdec", "v-ev": "results_verified_benchmixed_fulldec"},
    "4 Bench-day":     {"tr": "results_bench_day_train_lowdec_trainsplit", "a-ev": "results_bench_day_val_lowdec", "v-ev": "results_verified_benchday_fulldec"},
}
A_README = {  # recipe -> modality -> {phase: literal}
    "1 Verified":      {"cam": {"tr": .65, "v-ev": .34}, "lidar": {"tr": .51, "v-ev": .11}, "radar": {"tr": .78, "v-ev": .28}, "learned": {"tr": .76, "v-ev": .38}},
    "2 Auto@verified": {"cam": {"tr": .51, "a-ev": .35, "v-ev": .29}, "lidar": {"tr": .34, "a-ev": .15, "v-ev": .14}, "radar": {"tr": .68, "a-ev": .27, "v-ev": .14}, "learned": {"tr": .76, "a-ev": .46, "v-ev": .36}},
    "3 Bench-mixed":   {"cam": {"tr": .24, "a-ev": .32, "v-ev": .43}, "lidar": {"tr": .29, "a-ev": .30, "v-ev": .24}, "radar": {"tr": .13, "a-ev": .14, "v-ev": .17}, "learned": {"tr": .32, "a-ev": .31, "v-ev": .37}},
    "4 Bench-day":     {"cam": {"tr": .42, "a-ev": .50, "v-ev": .38}, "lidar": {"tr": .51, "a-ev": .47, "v-ev": .21}, "radar": {"tr": .39, "a-ev": .38, "v-ev": .33}, "learned": {"tr": .51, "a-ev": .48, "v-ev": .30}},
}

# Tables B/C/D -- AP-by-distance (nuScenes-style).  each row = [aps@0.5,@1,@2,@4, mAP, ATE, ASE].
BYDIST = [
    {"title": "DAY -- bench val, SINGLE split", "stem": "results_bench_day_val", "fusionkey": "equal",
     "readme": {"cam": [.04, .32, .50, .59, .36, .74, .26], "lidar": [.14, .25, .43, .55, .35, .63, .26],
                "radar": [.15, .23, .36, .48, .31, .79, .32], "fusion": [.09, .34, .51, .60, .38, .69, .24]}},
    {"title": "VERIFIED-DAY -- SINGLE split", "stem": "results_verified_benchday", "fusionkey": "learned",
     "readme": {"cam": [.01, .17, .38, .40, .24, None, None], "lidar": [.01, .04, .21, .32, .14, None, None],
                "radar": [.03, .06, .33, .47, .22, None, None], "fusion": [.00, .06, .30, .41, .19, None, None]}},
    {"title": "NIGHT -- 6-fold window-CV (tempcfar)", "cv": [f"results_night_tempcfar_fold{k}" for k in range(6)], "fusionkey": "learned",
     "readme": {"cam": [.01, .05, .12, .25, .11, 1.11, .29], "lidar": [.08, .25, .36, .40, .27, .70, .33],
                "radar": [.01, .03, .16, .33, .13, 1.18, .33], "fusion": [.09, .29, .47, .51, .34, .75, .29]}},
]

# Table E -- radar-input representation (night 6-fold mean): radar @2m/@4m/mAP, fusion @2m/@4m/mAP.
RADIN = [("plain", "results_night_fold"), ("bev", "results_night_bev_fold"),
         ("bevtop10", "results_night_bevtop10_fold"), ("tempcfar", "results_night_tempcfar_fold")]
E_README = {"plain": [.13, .26, .11, .40, .43, .28], "bev": [.10, .23, .09, .43, .46, .31],
            "bevtop10": [.11, .26, .10, .42, .46, .29], "tempcfar": [.16, .33, .13, .47, .51, .34]}

# Table G -- label-quality control: BY DEFINITION the 4-col table's col1 (verified labels) || col2
# (auto labels), re-tabulated to isolate GT quality -- so it reads the SAME canonical JSONs as A.
G = {"verified": {"tr": RECIPES["1 Verified"]["tr"], "v-ev": RECIPES["1 Verified"]["v-ev"]},
     "auto":     {"tr": RECIPES["2 Auto@verified"]["tr"], "a-ev": RECIPES["2 Auto@verified"]["a-ev"], "v-ev": RECIPES["2 Auto@verified"]["v-ev"]}}
G_README = {"cam": {"v_tr": .65, "v_vev": .34, "a_tr": .51, "a_aev": .35, "a_vev": .29},
            "lidar": {"v_tr": .51, "v_vev": .11, "a_tr": .34, "a_aev": .15, "a_vev": .14},
            "radar": {"v_tr": .78, "v_vev": .28, "a_tr": .68, "a_aev": .27, "a_vev": .14},
            "learned": {"v_tr": .76, "v_vev": .38, "a_tr": .76, "a_aev": .46, "a_vev": .36}}

DRIFT = []   # (table, cell, readme, json)
def chk(table, name, readme, got):
    if readme is None: return
    g = r2(got)
    if g is None: DRIFT.append((table, name, readme, "MISSING JSON")); return
    if abs(g - readme) > 0.005: DRIFT.append((table, name, readme, g))

MODS = ["cam", "lidar", "radar", "learned"]
MODLBL = {"cam": "camera", "lidar": "lidar", "radar": "radar", "learned": "fusion"}

def section_A():
    print("\n=== Table A: training-recipe comparison (AP@2m; fusion=learned) ===")
    for rc, phases in RECIPES.items():
        print(f"\n  [{rc}]  phases: {', '.join(phases)}")
        for mod in MODS:
            parts = []
            for ph, stem in phases.items():
                v = cell(stem, mod)
                chk(f"A/{rc}", f"{mod}/{ph}", A_README[rc][mod].get(ph), v)
                parts.append(f"{ph}={r2(v)}")
            print(f"    {MODLBL[mod]:<7} " + "  ".join(parts))
        for ph, stem in phases.items():
            pr = provenance(stem)
            print(f"      {ph:<5} <- {stem}.json   [{'pkl ok' if pr['have'] else 'pkl ABSENT'}]  repro: {pr['ev']}")

def _row_bydist(get, fusionkey):
    out = {}
    for mod in ["cam", "lidar", "radar"]:
        out[mod] = [get(mod, i) for i in range(4)] + [get(mod, "mAP"), get(mod, "ate"), get(mod, "ase")]
    out["fusion"] = [get(fusionkey, i) for i in range(4)] + [get(fusionkey, "mAP"), get(fusionkey, "ate"), get(fusionkey, "ase")]
    return out

def section_BCD():
    print("\n=== Tables B/C/D: AP-by-distance  [@0.5 @1 @2 @4 | mAP ATE ASE] ===")
    for t in BYDIST:
        print(f"\n  [{t['title']}]  fusion={t['fusionkey']}")
        if "cv" in t:
            get = lambda mod, f: (cvmean(t["cv"], mod, f)[0])
            src = f"mean of {t['cv'][0]}..fold5.json  (6-fold CV)"
        else:
            get = lambda mod, f: cell(t["stem"], mod, f)
            src = f"{t['stem']}.json"
        rows = _row_bydist(get, t["fusionkey"])
        for mod in ["cam", "lidar", "radar", "fusion"]:
            vals = rows[mod]; lit = t["readme"][mod]
            for i, (v, l) in enumerate(zip(vals, lit)):
                chk(t["title"], f"{mod}[{i}]", l, v)
            fmt = "  ".join(f"{r2(v)}" if v is not None else "  . " for v in vals)
            print(f"    {MODLBL.get(mod, mod):<7} {fmt}")
        pr = provenance(t["cv"][0] if "cv" in t else t["stem"])
        print(f"      <- {src}   repro: {pr['ev']}" + ("  (x6 folds)" if "cv" in t else ""))

def section_E():
    print("\n=== Table E: radar-input representation (night 6-fold mean) ===")
    print("    rep        radar@2m @4m mAP   fusion@2m @4m mAP")
    for rep, base in RADIN:
        stems = [f"{base}{k}" for k in range(6)]
        r2m = cvmean(stems, "radar", 2)[0]; r4m = cvmean(stems, "radar", 3)[0]; rmap = cvmean(stems, "radar", "mAP")[0]
        f2m = cvmean(stems, "learned", 2)[0]; f4m = cvmean(stems, "learned", 3)[0]; fmap = cvmean(stems, "learned", "mAP")[0]
        got = [r2m, r4m, rmap, f2m, f4m, fmap]
        for i, (v, l) in enumerate(zip(got, E_README[rep])): chk("E radar-input", f"{rep}[{i}]", l, v)
        print(f"    {rep:<10} " + "  ".join(f"{r2(v)}" for v in got))
    print(f"      <- mean of results_night_{{fold,bev_fold,bevtop10_fold,tempcfar_fold}}0..5.json")

def section_G():
    print("\n=== Table G: label-quality control (verified vs auto labels, same frames) ===")
    for mod in MODS:
        v_tr = cell(G["verified"]["tr"], mod); v_vev = cell(G["verified"]["v-ev"], mod)
        a_tr = cell(G["auto"]["tr"], mod); a_aev = cell(G["auto"]["a-ev"], mod); a_vev = cell(G["auto"]["v-ev"], mod)
        rm = G_README[mod]
        chk("G", f"{mod}/v_tr", rm["v_tr"], v_tr); chk("G", f"{mod}/v_vev", rm["v_vev"], v_vev)
        chk("G", f"{mod}/a_tr", rm["a_tr"], a_tr); chk("G", f"{mod}/a_aev", rm["a_aev"], a_aev); chk("G", f"{mod}/a_vev", rm["a_vev"], a_vev)
        print(f"    {MODLBL[mod]:<7} verified tr={r2(v_tr)} v-ev={r2(v_vev)}  |  auto tr={r2(a_tr)} a-ev={r2(a_aev)} v-ev={r2(a_vev)}")
    print(f"      verified <- {G['verified']['tr']}.json / {G['verified']['v-ev']}.json")
    print(f"      auto     <- {G['auto']['tr']}.json / {G['auto']['a-ev']}.json / {G['auto']['v-ev']}.json")

def drift_report():
    print("\n" + "=" * 70)
    if not DRIFT:
        print("DRIFT CHECK: clean -- every README literal matches its backing JSON.")
        return 0
    print(f"DRIFT CHECK: {len(DRIFT)} README cell(s) do NOT match any backing JSON:")
    for table, name, rdm, got in DRIFT:
        print(f"  [{table}] {name}: README={rdm}  JSON={got}")
    print("\nFix: update the README cell to the JSON value, or point it at the correct JSON.")
    return 1

if __name__ == "__main__":
    section_A(); section_BCD(); section_E(); section_G()
    sys.exit(drift_report())

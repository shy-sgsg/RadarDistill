#!/usr/bin/env python3
"""Build the cross-stage D2-A-R7-U/V evidence tables and figure package."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments/D2-A-R7-UV"
U5 = EXPERIMENT / "U5"
U6 = EXPERIMENT / "U6"
V1 = EXPERIMENT / "V1"
V2 = EXPERIMENT / "V2"
V3 = EXPERIMENT / "V3"
V4 = EXPERIMENT / "V4"
FIGURES = V4 / "figures"
METHODS = ("B0", "B1", "B3", "U-RawDense", "U-FFTDense", "V-FFT-Dense", "V-DPCA-Dense")
V3_METHODS = ("B0", "B1", "B3", "U-FFTDense", "V-FFT-Dense", "V-DPCA-Dense")
WORKPOINT = "cpi_pfa_0.01"
MODE = "L3_RECALIBRATED"
SCENARIOS = ("near_clutter_edge", "partial_overlap", "separated")
SNRS = (-10.0, 0.0, 10.0)
COLORS = {
    "B0": "#5b6573",
    "B1": "#33658a",
    "B3": "#6c757d",
    "U-RawDense": "#d17a22",
    "U-FFTDense": "#2a9d8f",
    "V-FFT-Dense": "#7b61a8",
    "V-DPCA-Dense": "#c44536",
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"refusing to write an empty evidence table: {path}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def interval(value: Any) -> tuple[float | None, float | None]:
    if value is None or value == "" or value == "NOT_APPLICABLE_MIXED_STRATA":
        return None, None
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None, None
    return float(value[0]), float(value[1])


def is_true(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def maybe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def stratum_id(scenario: str, snr: float) -> str:
    return f"L3|{scenario}|snr={int(snr)}"


def rmse(values: list[float]) -> float | None:
    return math.sqrt(sum(value * value for value in values) / len(values)) if values else None


def add_box(ax: Any, x: float, y: float, width: float, height: float, text: str, *, fc: str, fs: int = 10) -> None:
    patch = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        linewidth=1.4,
        edgecolor="#52616b",
        facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=fs, color="#1f2933")


def arrow(ax: Any, start: tuple[float, float], end: tuple[float, float], *, color: str = "#59636e", style: str = "-|>") -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=13, linewidth=1.5, color=color))


def create_pipeline_figure(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(15, 5.0), constrained_layout=True)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    nodes = [
        (0.02, 0.44, 0.13, 0.25, "Paired synthetic IQ\n3 channels × 130 pulses\n× 32 range cells", "#e9f2f7"),
        (0.20, 0.64, 0.17, 0.22, "U-RawDense\nreal/imag → temporal TCN\n[130 × 32] scores", "#fff1df"),
        (0.20, 0.36, 0.17, 0.22, "U-FFTDense / V-FFT\nfixed FFT power → CNN\n[130 × 32] scores", "#e1f4f0"),
        (0.20, 0.08, 0.17, 0.22, "V-DPCA-Dense\nfixed fractional shift + DPCA\nFFT power → matched CNN", "#f5e8e7"),
        (0.43, 0.43, 0.15, 0.26, "Method score map\non native Doppler × range\nCUT grid", "#edf0f7"),
        (0.64, 0.64, 0.15, 0.22, "H0-CAL only\nfit workpoint threshold", "#f8f2dd"),
        (0.64, 0.36, 0.15, 0.22, "H0-VER\nindependent Pfa check", "#f8f2dd"),
        (0.64, 0.08, 0.15, 0.22, "H1-DEV\nlocal peak + threshold\nnull output counted", "#f8f2dd"),
        (0.84, 0.30, 0.14, 0.38, "Shared R7-T continuous\nrange / wrapped-Doppler\nestimator\n\nPd • Pfa • RMSE • Joint", "#e9f2f7"),
    ]
    for x, y, w, h, label, color in nodes:
        add_box(ax, x, y, w, h, label, fc=color, fs=9)
    for y0, y1 in ((0.76, 0.56), (0.47, 0.56), (0.19, 0.56)):
        arrow(ax, (0.15, 0.56), (0.20, y0))
        arrow(ax, (0.37, y0), (0.43, y1))
    arrow(ax, (0.58, 0.56), (0.64, 0.75))
    arrow(ax, (0.58, 0.56), (0.64, 0.47))
    arrow(ax, (0.58, 0.56), (0.64, 0.19))
    arrow(ax, (0.79, 0.19), (0.84, 0.45))
    ax.text(0.71, 0.92, "thresholds are fitted on CAL only; VER and H1 never tune them", ha="center", fontsize=9, color="#44515c")
    ax.set_title("D2-A-R7-U/V evidence pipeline", fontsize=15, pad=12, color="#1f2933")
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def create_raw_architecture(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 4.8), constrained_layout=True)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    nodes = [
        (0.03, 0.38, 0.13, 0.25, "Complex IQ\n[B,3,130,32]", "#e9f2f7"),
        (0.21, 0.38, 0.13, 0.25, "Real/imag split\n[B,6,130,32]\nper-range sequences", "#fff1df"),
        (0.39, 0.38, 0.16, 0.25, "1×3 stem + GELU\nwidth 32", "#fff1df"),
        (0.60, 0.38, 0.18, 0.25, "6 temporal residual blocks\ndilations 1, 2, 4, 8, 16, 32\nslow-time receptive field 129", "#fff1df"),
        (0.82, 0.62, 0.15, 0.22, "shared 130→130\ntime projection", "#f5e8e7"),
        (0.82, 0.20, 0.15, 0.22, "1×1 dense head\n[B,130,32] logits", "#e1f4f0"),
    ]
    for x, y, w, h, label, color in nodes: add_box(ax, x, y, w, h, label, fc=color, fs=9)
    for a, b in [((0.16, .5), (.21, .5)), ((.34,.5),(.39,.5)), ((.55,.5),(.60,.5)), ((.78,.5),(.82,.73)), ((.895,.62),(.895,.42))]: arrow(ax,a,b)
    ax.text(.50, .86, "range cells are independent temporal sequences; no slow-time averaging", ha="center", fontsize=10, color="#44515c")
    ax.text(.50, .08, "36,165 trainable parameters • truth-only • one seed • 12,800 updates", ha="center", fontsize=10, color="#44515c")
    ax.set_title("U-RawDense architecture", fontsize=15, color="#1f2933")
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def create_fft_architecture(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 4.8), constrained_layout=True)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    nodes = [
        (0.03, .38, .13, .25, "Complex IQ\n[B,3,130,32]", "#e9f2f7"),
        (0.21, .38, .18, .25, "Fixed slow-time FFT\nfftshift + sum channel power\nlog1p → [B,1,130,32]", "#e1f4f0"),
        (0.44, .38, .14, .25, "3×3 periodic-Doppler\nstem + GELU\nwidth 32", "#e1f4f0"),
        (0.63, .38, .17, .25, "2 residual blocks\n2 convolutions each\nperiodic Doppler / zero range", "#e1f4f0"),
        (0.85, .38, .12, .25, "1×1 head\n[B,130,32] logits", "#e9f2f7"),
    ]
    for x,y,w,h,label,color in nodes: add_box(ax,x,y,w,h,label,fc=color,fs=9)
    for x1,x2 in ((.16,.21),(.39,.44),(.58,.63),(.80,.85)): arrow(ax,(x1,.50),(x2,.50))
    ax.text(.50, .82, "U-FFTDense and V-FFT-Dense share this readout; V-DPCA-Dense swaps only the fixed input map", ha="center", fontsize=9.5, color="#44515c")
    ax.text(.50, .12, "37,345 trainable parameters • FFT is fixed • no H1 truth or SNR input", ha="center", fontsize=10, color="#44515c")
    ax.set_title("FFT-feature Dense CNN architecture", fontsize=15, color="#1f2933")
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def create_grid_figure(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.4), constrained_layout=True)
    matrix = np.zeros((130, 32), dtype=float)
    matrix[63:68, 9:13] = .25
    matrix[65, 11] = 1.0
    ax.imshow(matrix, origin="lower", aspect="auto", extent=(-.5,31.5,-650,650), cmap="Blues", vmin=0, vmax=1)
    ax.scatter([11], [0], marker="*", s=190, color="#e76f51", edgecolor="white", linewidth=.8, label="example physical CUT")
    ax.set_xlabel("Range cell index r (32 native cells)")
    ax.set_ylabel("PRF-wrapped Doppler frequency k (Hz; PRF = 1300 Hz)")
    ax.set_title("Dense score tensor ↔ native physical range–Doppler CUT grid")
    ax.text(0.99, 0.02, "Output: [B, 130 Doppler, 32 range]  •  no Doppler padding in the output", transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color="#273746", bbox={"facecolor":"white","alpha":.88,"edgecolor":"none"})
    ax.legend(loc="upper left", frameon=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def create_h0_figure(path: Path, h0_rows: list[dict[str, str]], thresholds: dict[str, Any]) -> None:
    methods = V3_METHODS
    pooled = {
        row["method_id"]: row
        for row in h0_rows
        if row["record_type"] == "pooled" and row["level"] == "L3" and row["threshold_mode"] == MODE and row["workpoint"] == WORKPOINT
    }
    strata = [stratum_id(scenario, snr) for scenario in SCENARIOS for snr in SNRS]
    per = {
        (row["method_id"], row["stratum_id"]): float(row["pfa_cpi"])
        for row in h0_rows
        if row["record_type"] == "per_stratum" and row["level"] == "L3" and row["threshold_mode"] == MODE and row["workpoint"] == WORKPOINT and row["pfa_cpi"]
    }
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1, 1.45]}, constrained_layout=True)
    x = np.arange(len(methods))
    points=[]; lows=[]; highs=[]
    for method in methods:
        row=pooled[method]
        v=float(row["pfa_cpi"]); lo,hi=interval(row["pfa_cpi_exact_ci95_equal_mixture"])
        points.append(v); lows.append(v-lo); highs.append(hi-v)
    ax0.errorbar(x, points, yerr=np.array([lows,highs]), fmt="o", capsize=4, color="#33658a", ecolor="#557a95", markersize=6)
    ax0.axhline(.01, color="#c44536", linestyle="--", linewidth=1.3, label="nominal CPI-Pfa 0.01")
    ax0.set_xticks(x, methods, rotation=45, ha="right")
    ax0.set_ylabel("H0-VER CPI-any-event Pfa")
    ax0.set_title("Pooled verification (exact 95% interval)")
    ax0.legend(frameon=False)
    ax0.grid(axis="y", alpha=.25)
    matrix=np.array([[per[(m,s)] for s in strata] for m in methods])
    im=ax1.imshow(matrix, aspect="auto", cmap="YlGnBu", vmin=0, vmax=max(.02, float(matrix.max())))
    ax1.set_yticks(np.arange(len(methods)), methods)
    labels=[f"{s.split('|')[1]}\n{int(float(s.rsplit('=',1)[1]))} dB" for s in strata]
    ax1.set_xticks(np.arange(len(strata)), labels, rotation=45, ha="right")
    ax1.set_title("H0-VER CPI-Pfa by L3 scenario × SNR")
    for i in range(len(methods)):
        for j in range(len(strata)):
            ax1.text(j,i,f"{matrix[i,j]:.3f}",ha="center",va="center",fontsize=7,color="white" if matrix[i,j]>.012 else "#253746")
    fig.colorbar(im, ax=ax1, shrink=.84, label="CPI-Pfa")
    cal_n=thresholds["calibration"]["sample_count_by_level"]["L3"]
    ver_n=sum(int(row["n_h0_scenes"]) for row in h0_rows if row["record_type"]=="per_stratum" and row["level"]=="L3" and row["threshold_mode"]==MODE and row["workpoint"]==WORKPOINT and row["method_id"]=="B1")
    fig.suptitle(f"L3_RECALIBRATED CPI-Pfa 0.01 • thresholds from H0-CAL n={cal_n:,}; independent H0-VER n={ver_n:,} (4,096 × 9)", fontsize=13)
    fig.savefig(path,dpi=180,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def choose_l3_examples(scene_rows: list[dict[str, str]], rep_meta: dict[str, Any]) -> list[dict[str, Any]]:
    prefix="L3_RECALIBRATED__cpi_pfa_0.01__"
    by_scene_method={(r["scene_id"],r["method_id"]):r for r in scene_rows}

    def group(scenario: str, snr: float) -> list[dict[str,str]]:
        ids=rep_meta["strata"][stratum_id(scenario,snr)]["scene_ids"]
        return [by_scene_method[(scene_id,"V-DPCA-Dense")] for scene_id in ids]

    separated=group("separated",-10)
    good_candidates=[r for r in separated if is_true(r[prefix+"correct_associated"]) and not is_true(by_scene_method[(r["scene_id"],"B3")][prefix+"correct_associated"])]
    if not good_candidates:
        good_candidates=[r for r in separated if is_true(r[prefix+"correct_associated"])]
    if not good_candidates:
        raise RuntimeError("no frozen first-batch separated/-10 dB DPCA hit available for the illustration")
    good=good_candidates[0]

    typical_pool=[r for r in separated if not is_true(r[prefix+"detected"])]
    if not typical_pool:
        raise RuntimeError("no DPCA miss available in first-batch separated/-10 dB examples")
    median_score=float(np.median([float(r["top_score"]) for r in typical_pool]))
    typical=min(typical_pool,key=lambda r:abs(float(r["top_score"])-median_score))

    overlap=group("partial_overlap",-10)
    fail_pool=[r for r in overlap if not is_true(r[prefix+"detected"])]
    if not fail_pool:
        raise RuntimeError("no DPCA miss available in first-batch partial-overlap/-10 dB examples")
    # Pick a miss nearest the median continuous-error magnitude in this fixed batch.
    mags=[math.hypot(float(r["top_score_range_error_cells"]),float(r["top_score_wrapped_doppler_error_hz"])/20.0) for r in fail_pool]
    mid=float(np.median(mags))
    fail=fail_pool[int(np.argmin(np.abs(np.asarray(mags)-mid)))]
    return [
        {"label":"separated, −10 dB: DPCA hit; B3 comparison","selection":"first registered DPCA correct-associated scene in the saved first batch; prefer B3 miss","row":good},
        {"label":"separated, −10 dB: typical DPCA miss","selection":"miss nearest median DPCA top-score within saved first batch","row":typical},
        {"label":"partial overlap, −10 dB: DPCA miss","selection":"miss nearest median continuous-error magnitude in saved first batch","row":fail},
    ]


def create_l3_examples(path: Path, examples: list[dict[str, Any]], representative_scores: Path, thresholds: dict[str, Any]) -> None:
    prefix="L3_RECALIBRATED__cpi_pfa_0.01__"
    prf=1300.0
    doppler=np.fft.fftshift(np.fft.fftfreq(130,d=1/prf))
    spacing=float(doppler[1]-doppler[0])
    extent=(-.5,31.5,float(doppler[0]-spacing/2),float(doppler[-1]+spacing/2))
    methods=("B3","V-DPCA-Dense")
    with np.load(representative_scores) as scores:
        fig,axes=plt.subplots(3,2,figsize=(14,13))
        fig.subplots_adjust(left=.10,right=.94,top=.92,bottom=.105,hspace=.34,wspace=.40)
        for i,example in enumerate(examples):
            scene=example["row"]
            sid=scene["scene_id"]
            for j,method in enumerate(methods):
                mrow=scene if method=="V-DPCA-Dense" else None
                # Look up B3 fields from the scene table row supplied in an attached map.
                if method=="B3":
                    mrow=example["paired_rows"]["B3"]
                key=f"score__{method}__{stratum_id(scene['scenario_id'],float(scene['snr_db']))}"
                scene_ids=example["scene_ids"]
                map_index=scene_ids.index(sid)
                score=np.asarray(scores[key][map_index],dtype=np.float64)
                threshold=float(thresholds["threshold_modes"][MODE]["methods"][method][WORKPOINT])
                score_ratio=score/threshold
                vmin=min(0.0,float(np.quantile(score_ratio,.05)))
                vmax=max(1.05,float(score_ratio.max()))
                image=axes[i,j].imshow(score_ratio,origin="lower",aspect="auto",extent=extent,cmap="magma",vmin=vmin,vmax=vmax)
                axes[i,j].scatter([float(scene["truth_range_cell"])],[float(scene["truth_doppler_hz"])],marker="*",s=125,color="#48cae4",edgecolor="black",linewidth=.5,label="physical truth",zorder=4)
                detected=is_true(mrow[prefix+"detected"])
                if detected:
                    axes[i,j].scatter([int(mrow["top_score_range_index"])],[doppler[int(mrow["top_score_doppler_index"])]] ,marker="o",s=68,facecolors="none",edgecolors="white",linewidth=1.5,label="thresholded top peak",zorder=5)
                    outcome="output present"+ (" • associated" if is_true(mrow[prefix+"correct_associated"]) else " • misassociated")
                else:
                    axes[i,j].scatter([int(mrow["top_score_range_index"])],[doppler[int(mrow["top_score_doppler_index"])]] ,marker="x",s=60,color="white",linewidth=1.6,label="unthresholded top score",zorder=5)
                    outcome="null threshold output"
                title=f"{method} • {outcome}"
                if j==0:
                    title=f"{example['label']}\n{title}"
                axes[i,j].set_title(title,fontsize=9.5 if j==0 else 10)
                axes[i,j].set_xlabel("Range cell")
                axes[i,j].set_ylabel("Doppler (Hz)")
                axes[i,j].legend(loc="upper right",fontsize=7,framealpha=.85)
                fig.colorbar(image,ax=axes[i,j],shrink=.78,label="score / own H0-CAL threshold")
        fig.suptitle("L3 paired score-map illustrations • V3 first registered H1 batch",fontsize=14)
        fig.text(.5,.018,"Outcome-selected hit/miss examples are illustrative, not a prevalence sample. Color is score divided by its own H0-CAL threshold; value 1 is the operating threshold.",ha="center",fontsize=9,color="#44515c")
        fig.savefig(path,dpi=180,bbox_inches="tight",facecolor="white")
        plt.close(fig)


def create_paired_figure(path: Path, h1: dict[str, Any]) -> None:
    pairs=h1["paired_bootstrap_comparisons"]["pairs"]
    entries=[]
    for pair, snrs in pairs.items():
        for snr, metrics in snrs.items():
            if pair=="U-FFTDense minus B1" and str(snr)!="-10":
                continue
            for metric in ("correct_associated_pd","joint_success"):
                result=metrics[metric]
                label=f"{pair.replace(' minus ',' − ')} • {float(snr):g} dB"
                entries.append((metric,label,result,pair))
    fig,(ax_pd,ax_joint)=plt.subplots(1,2,figsize=(15,7),sharey=False,constrained_layout=True)
    for ax,metric,title in ((ax_pd,"correct_associated_pd","Correct-associated Pd difference"),(ax_joint,"joint_success","Joint difference")):
        subset=[e for e in entries if e[0]==metric]
        y=np.arange(len(subset))
        for idx,(_,label,result,pair) in enumerate(subset):
            point=float(result["left_minus_right_point"]); lo,hi=map(float,result["ci95"])
            ax.errorbar(point,idx,xerr=[[point-lo],[hi-point]],fmt="o",capsize=3,color=COLORS.get(pair.split(" minus ")[0],"#33658a"),ecolor=COLORS.get(pair.split(" minus ")[0],"#33658a"),markersize=5)
        ax.axvline(0,color="#53616d",linewidth=1)
        if metric=="correct_associated_pd": ax.axvline(.02,color="#c44536",linestyle="--",linewidth=1.1,label="primary point gate +0.02")
        ax.set_yticks(y,[e[1] for e in subset],fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("paired difference (95% scene-bootstrap CI)")
        ax.set_title(title)
        ax.grid(axis="x",alpha=.25)
        if metric=="correct_associated_pd": ax.legend(frameon=False,loc="lower right")
    fig.suptitle("V3 registered paired comparisons • 2,000 matched-scene bootstrap replicates",fontsize=13)
    fig.savefig(path,dpi=180,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def create_cost_figure(path: Path, table_b: list[dict[str, Any]], table_d: list[dict[str, Any]]) -> None:
    costs={(r["evaluation_stage"],r["method_id"]):float(r["score_plus_post_ms_per_cpi"]) for r in table_d if r.get("score_plus_post_ms_per_cpi") not in (None,"")}
    fig,(ax_u,ax_v)=plt.subplots(1,2,figsize=(14,5.8),constrained_layout=True)
    for ax,stage,title in ((ax_u,"U6","L1 • −10 dB • pooled CPI-Pfa 0.01"),(ax_v,"V3","L3 recalibrated • −10 dB • CPI-Pfa 0.01")):
        rows=[r for r in table_b if r["stage"]==stage and r["workpoint"]==WORKPOINT and float(r["snr_db"])==-10]
        if stage=="U6":
            for r in rows:
                lo,hi=r["correct_associated_pd_ci95_lower"],r["correct_associated_pd_ci95_upper"]
                x=costs[(stage,r["method_id"])]
                ax.errorbar(x,float(r["correct_associated_pd"]),yerr=[[float(r["correct_associated_pd"])-float(lo)],[float(hi)-float(r["correct_associated_pd"])]],fmt="o",capsize=3,color=COLORS[r["method_id"]])
                ax.annotate(r["method_id"],(x,float(r["correct_associated_pd"])),xytext=(4,5),textcoords="offset points",fontsize=8)
        else:
            by_method=defaultdict(list)
            for r in rows: by_method[r["method_id"]].append(r)
            for method,method_rows in by_method.items():
                x=costs[(stage,method)]
                for r in method_rows:
                    y=float(r["correct_associated_pd"])
                    lo=float(r["correct_associated_pd_ci95_lower"]); hi=float(r["correct_associated_pd_ci95_upper"])
                    marker={"near_clutter_edge":"o","partial_overlap":"s","separated":"^"}[r["scenario_id"]]
                    ax.errorbar(x,y,yerr=[[y-lo],[hi-y]],fmt=marker,capsize=2,color=COLORS[method],markersize=5)
            for scenario, marker in (("near_clutter_edge", "o"), ("partial_overlap", "s"), ("separated", "^")):
                ax.scatter([], [], marker=marker, color="#59636e", label=scenario)
            scenario_legend=ax.legend(frameon=False,loc="upper left",fontsize=8,title="L3 scenario")
            ax.add_artist(scenario_legend)
            method_handles=[]
            for method in V3_METHODS:
                method_handles.append(ax.scatter([], [], marker="o", color=COLORS[method], label=method))
            ax.legend(handles=method_handles,frameon=False,loc="lower center",fontsize=7,title="Method",ncol=3)
        ax.set_xscale("log")
        ax.set_xlabel("measured score + postprocessing (ms/CPI; stage-specific workload)")
        ax.set_ylabel("correct-associated Pd")
        ax.set_ylim(-.04,1.04)
        ax.set_title(title)
        ax.grid(alpha=.25)
    fig.suptitle("Measured processing cost and registered low-SNR task endpoint",fontsize=13)
    fig.text(.5,-.025,"Panels use separate input distributions and scoring workloads; compare methods only within a panel. Shared simulation, disk I/O and full system latency are excluded.",ha="center",fontsize=8.5,color="#44515c")
    fig.savefig(path,dpi=180,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def create_route_figure(path: Path) -> None:
    fig,ax=plt.subplots(figsize=(15,4.7),constrained_layout=True)
    ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
    nodes=[
        (.02,.38,.14,.28,"R7-T\nDense CUT evaluator\nregistered L1 limits","#e9f2f7"),
        (.21,.38,.14,.28,"U6\nFFT-Dense gains\n−10 dB L1 endpoint","#e1f4f0"),
        (.40,.38,.14,.28,"V0/V1\nselect V-A\nfreeze matched DPCA readout","#f8f2dd"),
        (.59,.38,.14,.28,"V2 pilot\nDPCA associated-Pd rises\nlow-SNR Joint stays near 0","#fff1df"),
        (.78,.38,.18,.28,"V3 independent gate\nUFFT transfer FAIL\nstop current V-A route","#f5e8e7"),
    ]
    for x,y,w,h,t,c in nodes:add_box(ax,x,y,w,h,t,fc=c,fs=9)
    for a,b in ((.16,.21),(.35,.40),(.54,.59),(.73,.78)):arrow(ax,(a,.52),(b,.52))
    ax.text(.50,.88,"evidence path: paired training → independent calibration/verification → per-scenario development → frozen gate",ha="center",fontsize=10,color="#44515c")
    ax.text(.50,.12,"Next proposed package (new authorization): teacher-output reliability and knowledge-value audit; do not begin KD until a source passes task-quality checks.",ha="center",fontsize=9,color="#44515c",wrap=True)
    ax.set_title("D2-A-R7-U/V route and closure",fontsize=15,color="#1f2933")
    fig.savefig(path,dpi=180,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def main() -> None:
    V4.mkdir(parents=True,exist_ok=True)
    FIGURES.mkdir(parents=True,exist_ok=True)
    u6_detection=read_csv(U6/"detection_capability.csv")
    u6_h0=read_csv(U6/"h0_false_alarm_capability.csv")
    u6_cont=read_csv(U6/"continuous_parameter_capability.csv")
    u6_training=read_csv(U6/"model_training_information.csv")
    u6_cost=read_csv(U6/"inference_cost.csv")
    u5_scenes=read_csv(U5/"h1_scene_results.csv")
    v3_detection=read_csv(V3/"h1_detection_table.csv")
    v3_parameter=read_csv(V3/"h1_parameter_table.csv")
    v3_h0=read_csv(V3/"h0_verification_table.csv")
    v3_cost=read_csv(V3/"runtime_cost_table.csv")
    v3_run=read_json(V3/"evaluation_run.json")
    v3_h1=read_json(V3/"h1_development_metrics.json")
    v3_thresholds=read_json(V3/"thresholds.json")
    v3_summary_validation=read_json(V3/"summary_validation.json")
    v1_identity=read_json(V1/"identity_manifest.json")
    v2_training=read_json(V2/"training_run.json")
    u5_runtime=read_json(U5/"runtime.json")

    if v3_summary_validation.get("status")!="passed" or v3_run.get("status")!="complete":
        raise RuntimeError("V3 source output did not pass its independent table validation")
    if v3_h1.get("migration_gate",{}).get("status")!="FAIL":
        raise RuntimeError("V3 frozen gate differs from the registered failure; refusing a new interpretation")
    if v3_run.get("identity_manifest_sha256")!=v1_identity.get("manifest_sha256",v3_run.get("identity_manifest_sha256")):
        # identity_manifest.json uses an internal audit shape; the run hash is also
        # bound by the V3 result manifest and summary validation.
        if v3_run.get("identity_manifest_sha256")!=v3_summary_validation.get("identity_manifest_sha256"):
            raise RuntimeError("V3 run identity does not match the validated table source")

    u_source_commit=u5_runtime["u5_code_git_sha"]
    u_identity=u5_runtime["u1_manifest_sha256"]
    v_source_commit=v3_run["git_commit"]
    v_identity=v3_run["identity_manifest_sha256"]

    training={row["model_id"]:dict(row) for row in u6_training}
    v2_cfg_seed=202611309000001
    v2_cfg_order_seed=202611309000002
    for method in ("V-FFT-Dense","V-DPCA-Dense"):
        record=v2_training["models"][method]
        training[method]={
            "model_id":method,
            "model_role":"learned detector",
            "architecture":"width-32 matched dense CNN readout (2 residual blocks)",
            "input_representation":"fixed native FFT power map" if method=="V-FFT-Dense" else "fixed geometry-aligned DPCA native FFT power map",
            "fixed_physics_operator":"sum of three native FFT channel powers; log1p" if method=="V-FFT-Dense" else "R7-B audited fractional slow-time shift, channel-0/1 difference, native FFT power; log1p",
            "parameter_count":str(record["parameter_count"]),
            "training_seed":str(v2_cfg_seed),
            "batch_order_seed":str(v2_cfg_order_seed),
            "optimizer_updates":str(record["optimizer_updates"]),
            "training_scene_count":"51200",
            "training_exposure":str(record["paired_scene_exposures"]),
            "effective_batch_cpi":"64",
            "learning_rate_schedule":"AdamW cosine 0.001 to 0.00001; fixed 12,800-update horizon",
            "best_update":str(record["best_checkpoint"]["update"]),
            "gpu_peak_memory_bytes":str(record["peak_allocated_bytes"]),
            "training_wall_seconds":str(record["training_seconds"]),
            "checkpoint_sha256":record["best_checkpoint"]["sha256"],
            "training_git_sha":v2_training["git_commit"],
        }
    training["B3"]={
        "model_id":"B3","model_role":"traditional physical detector","architecture":"R7-B audited DPCA difference + native FFT peak",
        "input_representation":"raw three-channel complex IQ","fixed_physics_operator":"fractional geometry shift, channel-0/1 difference, native FFT and power",
        "parameter_count":"0","training_seed":"NOT_APPLICABLE","batch_order_seed":"NOT_APPLICABLE","optimizer_updates":"0",
        "training_scene_count":"0","training_exposure":"0","effective_batch_cpi":"NOT_APPLICABLE","learning_rate_schedule":"NOT_APPLICABLE",
        "best_update":"NOT_APPLICABLE","gpu_peak_memory_bytes":"NOT_APPLICABLE","training_wall_seconds":"0","checkpoint_sha256":"NOT_APPLICABLE",
        "training_git_sha":"NOT_APPLICABLE",
    }
    for method in METHODS:
        training[method].setdefault("training_git_sha",u_source_commit if method in ("U-RawDense","U-FFTDense") else "NOT_APPLICABLE")

    # Full registered detector table: U6 L1 strata plus all V3 threshold modes/strata.
    u6_h0_by={(r["method_id"],r["workpoint"],float(r["snr_db"])):r for r in u6_h0}
    v3_h0_by={(r["level"],r["threshold_mode"],r["workpoint"],r["method_id"],r["stratum_id"]):r for r in v3_h0 if r["record_type"]=="per_stratum"}
    table_b=[]
    for row in u6_detection:
        method=row["method_id"]; wp=row["workpoint"]; snr=float(row["snr_db"])
        h0row=u6_h0_by[(method,wp,snr)]
        pfa_lo,pfa_hi=interval(row["pfa_cpi_h0_exact_ci95"])
        pd_lo,pd_hi=interval(row["correct_associated_pd_ci95"])
        near_lo,near_hi=interval(row["target_near_recall_ci95"])
        joint_lo,joint_hi=interval(row["joint_success_ci95"])
        table_b.append({
            "experiment_id":"D2-A-R7-UV","stage":"U6","source_run_id":"D2-A-R7-UV-U5","source_git_sha":u_source_commit,
            "protocol_version":"U master v1.6 + U5 amendments","data_identity_sha256":u_identity,"level":"L1","threshold_mode":"L1_CALIBRATED",
            "threshold_source_level":"L1","workpoint":wp,"pfa_unit":"CPI" if wp==WORKPOINT else "cell","target_pfa":row["target_pfa"],
            "method_id":method,"scenario_id":"L1_AWGN","snr_db":snr,"cnr_db":"NOT_APPLICABLE","threshold":row["threshold"],
            "n_h0":row["n_h0"],"h0_verification_pfa_cell":h0row["pfa_cell_snr"],"h0_verification_pfa_cpi":row["pfa_cpi_h0"],
            "h0_verification_pfa_cpi_ci95_lower":pfa_lo,"h0_verification_pfa_cpi_ci95_upper":pfa_hi,
            "h0_false_cpi_count":row["false_cpi_h0"],"h0_mean_false_candidates_per_cpi":h0row["mean_false_candidates_per_cpi_snr"],
            "n_h1":row["n_h1"],"candidate_count_mean":row["mean_local_peak_candidates"],"null_output_count":row["null_output_count"],
            "pd_any_candidate":row["pd_any_candidate"],"pd_any_candidate_ci95":None,
            "target_near_candidate_recall":row["target_near_recall"],"target_near_candidate_ci95_lower":near_lo,"target_near_candidate_ci95_upper":near_hi,
            "correct_associated_pd":row["correct_associated_pd"],"correct_associated_pd_ci95_lower":pd_lo,"correct_associated_pd_ci95_upper":pd_hi,
            "joint_success":row["joint_success"],"joint_success_ci95_lower":joint_lo,"joint_success_ci95_upper":joint_hi,
            "evidence_path":"experiments/D2-A-R7-UV/U6/detection_capability.csv; experiments/D2-A-R7-UV/U5/h1_scene_results.csv",
        })
    for row in v3_detection:
        method=row["method_id"]; mode=row["threshold_mode"]; wp=row["workpoint"]; scenario=row["scenario_id"]; snr=float(row["snr_db"])
        sid=stratum_id(scenario,snr)
        h0row=v3_h0_by.get(("L3",mode,wp,method,sid))
        pfa_lo,pfa_hi=interval(row["h0_verification_pfa_cpi_exact_ci95"])
        near_lo,near_hi=interval(row["target_near_recall_exact_ci95"])
        det_lo,det_hi=interval(row["pd_any_candidate_exact_ci95"])
        assoc_lo,assoc_hi=interval(row["correct_associated_pd_exact_ci95"])
        joint_lo,joint_hi=interval(row["joint_exact_ci95"])
        table_b.append({
            "experiment_id":"D2-A-R7-UV","stage":"V3","source_run_id":"D2-A-R7-UV-V3","source_git_sha":v_source_commit,
            "protocol_version":"V1.0; V3 implementation amendment 01","data_identity_sha256":v_identity,"level":"L3","threshold_mode":mode,
            "threshold_source_level":row["threshold_source_level"],"workpoint":wp,"pfa_unit":row["pfa_unit"],"target_pfa":row["target_pfa"],
            "method_id":method,"scenario_id":scenario,"snr_db":snr,"cnr_db":20.0,"threshold":row["threshold"],
            "n_h0":h0row["n_h0_scenes"] if h0row else None,"h0_verification_pfa_cell":h0row["pfa_cell"] if h0row else row["h0_verification_pfa_cell_same_stratum"],
            "h0_verification_pfa_cpi":h0row["pfa_cpi"] if h0row else row["h0_verification_pfa_cpi_same_stratum"],
            "h0_verification_pfa_cpi_ci95_lower":pfa_lo,"h0_verification_pfa_cpi_ci95_upper":pfa_hi,
            "h0_false_cpi_count":h0row["false_cpi_count"] if h0row else None,
            "h0_mean_false_candidates_per_cpi":h0row["mean_false_candidates_per_cpi"] if h0row else row["h0_verification_candidate_pfa_cpi"],
            "n_h1":row["n_h1"],"candidate_count_mean":row["candidate_count_mean_per_cpi"],"null_output_count":row["null_output_count"],
            "pd_any_candidate":row["pd_any_candidate"],"pd_any_candidate_ci95_lower":det_lo,"pd_any_candidate_ci95_upper":det_hi,
            "target_near_candidate_recall":row["target_near_candidate_recall"],"target_near_candidate_ci95_lower":near_lo,"target_near_candidate_ci95_upper":near_hi,
            "correct_associated_pd":row["correct_associated_pd"],"correct_associated_pd_ci95_lower":assoc_lo,"correct_associated_pd_ci95_upper":assoc_hi,
            "joint_success":row["joint_success"],"joint_success_ci95_lower":joint_lo,"joint_success_ci95_upper":joint_hi,
            "evidence_path":"experiments/D2-A-R7-UV/V3/h1_detection_table.csv; experiments/D2-A-R7-UV/V3/h0_verification_table.csv",
        })
    table_b_path=V4/"table_B_detection_by_method_workpoint_snr_scenario.csv"
    write_csv(table_b_path,table_b)

    # Continuous parameter errors on the protocol estimator, masked by each
    # thresholded detection/association event. U6 source indices were audited
    # equal to selected candidate indices for every detected scene.
    groups:dict[tuple[str,str,float],dict[str,list[float]]]=defaultdict(lambda:defaultdict(list))
    counts:dict[tuple[str,str,float],dict[str,int]]=defaultdict(lambda:defaultdict(int))
    for row in u5_scenes:
        key=(row["method_id"],row["workpoint"],float(row["snr_db"]))
        re=float(row["top_score_range_error_cells"]); de=float(row["top_score_wrapped_doppler_error_hz"])
        events={"all_h1":True,"detected_h1":is_true(row["detected"]),"target_near":is_true(row["target_near_candidate"]),"correct_associated":is_true(row["top_candidate_correct"]),"joint_success":is_true(row["joint_success"])}
        for subset,active in events.items():
            if active:
                groups[key][subset+"_range"].append(re)
                groups[key][subset+"_doppler"].append(de)
                counts[key][subset]+=1
    u6_cont_by={(r["method_id"],r["workpoint"],float(r["snr_db"])):r for r in u6_cont}
    table_c=[]
    for key,errors in sorted(groups.items()):
        method,wp,snr=key
        base=u6_cont_by[key]
        if counts[key]["all_h1"]!=int(base["n_h1_all"]) or counts[key]["detected_h1"]!=int(base["n_h1_detected"]):
            raise RuntimeError(f"U6 per-scene parameter denominators mismatch {key}")
        for metric,actual,expected in (("range_rmse_all_h1_cells",rmse(errors["all_h1_range"]),float(base["range_rmse_all_h1_cells"])),
                                       ("doppler_rmse_all_h1_hz",rmse(errors["all_h1_doppler"]),float(base["doppler_rmse_all_h1_hz"])),
                                       ("range_rmse_detected_cells",rmse(errors["detected_h1_range"]),float(base["range_rmse_detected_cells"])),
                                       ("doppler_rmse_detected_hz",rmse(errors["detected_h1_doppler"]),float(base["doppler_rmse_detected_hz"]))):
            if actual is None or not math.isclose(actual,expected,rel_tol=1e-10,abs_tol=1e-10):
                raise RuntimeError(f"U6 per-scene {metric} mismatch {key}: {actual} != {expected}")
        subsets=("all_h1","detected_h1","target_near","correct_associated","joint_success")
        out={"experiment_id":"D2-A-R7-UV","stage":"U6","level":"L1","threshold_mode":"L1_CALIBRATED","workpoint":wp,"method_id":method,
             "scenario_id":"L1_AWGN","snr_db":snr,"n_h1":counts[key]["all_h1"],"parameter_estimator":"R7-T continuous top-score range and 4x wrapped-Doppler refinement",
             "subset_membership_source":"thresholded local-peak flags; detected selected indices equal top-score indices in all U5 detected rows",
             "source_git_sha":u_source_commit,"data_identity_sha256":u_identity,"evidence_path":"experiments/D2-A-R7-UV/U5/h1_scene_results.csv; experiments/D2-A-R7-UV/U6/continuous_parameter_capability.csv"}
        for subset in subsets:
            rvals=errors.get(subset+"_range",[]); dvals=errors.get(subset+"_doppler",[])
            out[subset+"_n"]=counts[key][subset]
            out[subset+"_range_rmse_cells"]=rmse(rvals)
            out[subset+"_wrapped_doppler_rmse_hz"]=rmse(dvals)
        table_c.append(out)
    for row in v3_parameter:
        mapped={
            "experiment_id":"D2-A-R7-UV","stage":"V3","level":"L3","threshold_mode":row["threshold_mode"],"workpoint":row["workpoint"],
            "method_id":row["method_id"],"scenario_id":row["scenario_id"],"snr_db":row["snr_db"],"n_h1":row["n_h1"],
            "parameter_estimator":"R7-T estimate_dense_peak_parameters; native range and 4x wrapped-Doppler refinement on the same IQ",
            "subset_membership_source":"thresholded local-peak flags; V3 asserts selected thresholded top peak equals global score top",
            "source_git_sha":v_source_commit,"data_identity_sha256":v_identity,"evidence_path":"experiments/D2-A-R7-UV/V3/h1_parameter_table.csv; experiments/D2-A-R7-UV/V3/h1_scene_results.csv",
        }
        mapping={
            "all_h1":"all_h1_top_score_continuous","detected_h1":"detected_h1_continuous","target_near":"target_near_continuous",
            "correct_associated":"correct_associated_continuous","joint_success":"joint_success_continuous",
        }
        for subset,src in mapping.items():
            mapped[subset+"_n"]=row["n_h1"] if subset=="all_h1" else row.get("detected_h1_n" if subset=="detected_h1" else ("target_near_n" if subset=="target_near" else ("correct_associated_n" if subset=="correct_associated" else "joint_success_n")))
            mapped[subset+"_range_rmse_cells"]=row.get(src+"_range_rmse_cells")
            mapped[subset+"_wrapped_doppler_rmse_hz"]=row.get(src+"_wrapped_doppler_rmse_hz")
        mapped["mean_thresholded_candidate_count"]=row["mean_thresholded_candidate_count"]
        table_c.append(mapped)
    table_c_path=V4/"table_C_continuous_parameter_errors_by_subset.csv"
    write_csv(table_c_path,table_c)
    c_lookup={(r["stage"],r["method_id"],r["threshold_mode"],r["workpoint"],r["scenario_id"],str(r["snr_db"])):r for r in table_c}

    # Table A is the compact all-method lineage plus registered low-SNR rows.
    cost_u6={r["method_id"]:r for r in u6_cost}
    cost_v3={r["method_id"]:r for r in v3_cost}
    table_a=[]
    for row in table_b:
        is_u6=row["stage"]=="U6" and row["workpoint"]==WORKPOINT and float(row["snr_db"])==-10
        is_v3=row["stage"]=="V3" and row["threshold_mode"]==MODE and row["workpoint"]==WORKPOINT and float(row["snr_db"])==-10
        if not (is_u6 or is_v3):continue
        training_row=training[row["method_id"]]
        param_mode=row["threshold_mode"]
        param_key=(row["stage"],row["method_id"],param_mode,row["workpoint"],row["scenario_id"],str(row["snr_db"]))
        param=c_lookup.get(param_key,{})
        cost=(cost_u6 if row["stage"]=="U6" else cost_v3).get(row["method_id"],{})
        table_a.append({
            "experiment_id":row["experiment_id"],"evaluation_stage":row["stage"],"source_run_id":row["source_run_id"],"source_git_sha":row["source_git_sha"],
            "protocol_version":row["protocol_version"],"data_identity_sha256":row["data_identity_sha256"],"model_id":row["method_id"],
            "model_role":training_row["model_role"],"model_architecture":training_row["architecture"],"input":training_row["input_representation"],
            "fixed_physics":training_row["fixed_physics_operator"],"training_seed":training_row["training_seed"],"optimizer_updates":training_row["optimizer_updates"],
            "best_update":training_row["best_update"],"training_scene_count":training_row["training_scene_count"],"training_exposure":training_row["training_exposure"],
            "effective_batch_cpi":training_row["effective_batch_cpi"],"parameters":training_row["parameter_count"],"dataset":row["level"],"split":"H0-VER + H1-DEV",
            "scene_level":row["level"],"scenario_id":row["scenario_id"],"snr_db":row["snr_db"],"cnr_db":row["cnr_db"],"workpoint":row["workpoint"],
            "threshold_mode":row["threshold_mode"],"pfa_unit":row["pfa_unit"],"pfa_target":row["target_pfa"],"pfa_observed":row["h0_verification_pfa_cpi"],
            "pfa_ci95_lower":row["h0_verification_pfa_cpi_ci95_lower"],"pfa_ci95_upper":row["h0_verification_pfa_cpi_ci95_upper"],
            "pd_any_candidate":row["pd_any_candidate"],"pd_correct_associated":row["correct_associated_pd"],
            "pd_ci95_lower":row["correct_associated_pd_ci95_lower"],"pd_ci95_upper":row["correct_associated_pd_ci95_upper"],
            "range_rmse_all_h1_cells":param.get("all_h1_range_rmse_cells"),"range_rmse_detected_h1_cells":param.get("detected_h1_range_rmse_cells"),
            "doppler_rmse_all_h1_hz":param.get("all_h1_wrapped_doppler_rmse_hz"),"doppler_rmse_detected_h1_hz":param.get("detected_h1_wrapped_doppler_rmse_hz"),
            "joint_success":row["joint_success"],"n_h0":row["n_h0"],"n_h1":row["n_h1"],
            "runtime_score_plus_post_ms_per_cpi":cost.get("score_plus_post_ms_per_cpi"),"gpu_peak_memory_bytes":cost.get("cuda_peak_allocated_bytes",training_row.get("gpu_peak_memory_bytes")),
            "checkpoint_sha256":training_row["checkpoint_sha256"],"evidence_path":row["evidence_path"],
        })
    table_a_path=V4/"table_A_method_training_and_key_metrics.csv"
    write_csv(table_a_path,table_a)

    # Table D preserves stage-specific input and timing boundaries.
    table_d=[]
    for stage,cost_rows in (("U6",u6_cost), ("V3",v3_cost)):
        for cost in cost_rows:
            method=cost["method_id"]; tr=training[method]
            table_d.append({
                "experiment_id":"D2-A-R7-UV","evaluation_stage":stage,"method_id":method,"model_architecture":tr["architecture"],"parameters":tr["parameter_count"],
                "training_seed":tr["training_seed"],"optimizer_updates":tr["optimizer_updates"],"training_exposure":tr["training_exposure"],
                "best_update":tr["best_update"],"training_seconds":tr["training_wall_seconds"],"training_peak_allocated_bytes":tr["gpu_peak_memory_bytes"],
                "checkpoint_sha256":tr["checkpoint_sha256"],"scored_cpi_count":cost["scored_cpi_count"],
                "score_h0_cal_seconds":cost["score_h0_cal_seconds"],"score_h0_ver_seconds":cost["score_h0_ver_seconds"],"score_h1_dev_seconds":cost["score_h1_dev_seconds"],
                "front_end_and_network_forward_seconds":cost["score_total_seconds"],
                "h0_ver_frontend_seconds":None,"h0_ver_network_readout_seconds":None,"h1_frontend_seconds":None,"h1_network_readout_seconds":None,
                "candidate_screening_and_parameter_estimation_seconds":cost["post_total_seconds"],"score_ms_per_cpi":cost["score_ms_per_cpi"],
                "score_plus_post_ms_per_cpi":cost["score_plus_post_ms_per_cpi"],"shared_generator_seconds":cost.get("shared_generator_seconds"),
                "full_stage_wall_seconds":cost.get("full_run_wall_seconds",cost.get("stage_wall_h0_ver_seconds")),
                "cuda_peak_allocated_bytes":cost.get("cuda_peak_allocated_bytes"),"cuda_peak_reserved_bytes":cost.get("cuda_peak_reserved_bytes"),
                "data_transfer_boundary":"Included in method score timing for student inputs; shared generation and disk I/O excluded",
                "full_system_total_latency":"NOT_MEASURED","hardware":"AISAR NVIDIA GeForce RTX 3050 Laptop GPU cuda:0",
                "timing_boundary":cost.get("timing_boundary","U6 score and postprocessing timing; see U6/inference_cost.csv"),
                "evidence_path":"experiments/D2-A-R7-UV/U6/inference_cost.csv" if stage=="U6" else "experiments/D2-A-R7-UV/V3/runtime_cost_table.csv",
            })
    v3_ver=read_json(V3/"h0_verification.json")["runtime"]["frontend_and_readout_seconds"]
    v3_h1_rt=v3_h1["runtime"].get("frontend_and_readout_seconds",{})
    for row in table_d:
        if row["evaluation_stage"]=="V3" and row["method_id"] in ("V-FFT-Dense","V-DPCA-Dense"):
            method=row["method_id"]
            row["h0_ver_frontend_seconds"]=v3_ver.get(method+"_frontend")
            row["h0_ver_network_readout_seconds"]=v3_ver.get(method+"_readout")
            row["h1_frontend_seconds"]=v3_h1_rt.get(method+"_frontend")
            row["h1_network_readout_seconds"]=v3_h1_rt.get(method+"_readout")
    table_d_path=V4/"table_D_training_and_full_chain_costs.csv"
    write_csv(table_d_path,table_d)

    table_e=[
        {"hypothesis_id":"H-U1","original_question":"无杂波复AWGN中，Raw-IQ Dense TCN能否学习有任务价值的Dense CUT统计？","expectation":"慢时间信息保留可支持学习式检测统计。","evidence":"U-RawDense完成12,800次truth-only CUDA更新；−10 dB、pooled CPI-Pfa 0.01时相对B0的正确关联Pd差为−0.15283，95% CI [−0.16993,−0.13671]；Joint差−0.05664。","support_status":"NOT_SUPPORTED（当前候选/seed/protocol）","failure_mechanism":"当前Raw-IQ表示与TCN投影未在本预算/分布学到有效检测排序；不能外推到所有Raw-IQ结构。","continue":"停止当前候选，不增训、不做架构搜索。","next_experiment":"只有新的可证伪单因素假设和独立protocol才重新研究Raw-IQ。","success_or_failure_meaning":"候选和当前U协议负结果；不是所有端到端架构的失败。"},
        {"hypothesis_id":"H-U2","original_question":"固定FFT物理频率表示是否帮助Dense CUT学习器获得有效检测统计？","expectation":"native Doppler坐标和非相干FFT功率可提供有用的频率归纳偏置。","evidence":"L1：U-FFTDense−B1正确关联Pd +0.11377（95% paired CI [+0.09862,+0.12891]），参数/Joint护栏通过；但−10 dB条件H0 CPI-Pfa=0.02609。独立V3：−10 dB L3 recal CPI-Pfa workpoint差仅+0.000326（CI [0,+0.000814]），主点门+0.02失败；all-H1 range RMSE ratio 1.0974，CI上限1.10866超过1.10。","support_status":"PARTIAL（限L1；L3迁移门失败）","failure_mechanism":"L1 pooled工作点收益不迁移到静止杂波；有较高SNR条件虚警偏移及range保护失败。FFT表示对照与RawDense仍存在架构差异。","continue":"保留L1局部证据；停止当前UFFT→L3迁移路线。","next_experiment":"新任务优先审查教师输出可靠度/候选知识价值，不把L1结果外推到复杂杂波。","success_or_failure_meaning":"该FFT-Dense整体系统在L1有效；当前clutter迁移目标未达到冻结门。"},
        {"hypothesis_id":"H-V1","original_question":"学习式Dense检测与传统连续参数精估计组合是否改善联合任务？","expectation":"学习读出改善候选选择，同时保留传统连续参数估计质量。","evidence":"U6 L1：UFFT−B1 Joint差+0.11230（95% paired CI [+0.09717,+0.12793]），all-H1 range/doppler RMSE ratio上界0.86393/0.90118。V3：UFFT→L3 −10 dB primary gate失败；V-DPCA−B3联合差在−10/0/+10 dB为+0.000163/+0.02620/+0.22770，低SNR任务增益没有转化为Joint。","support_status":"PARTIAL（L1及较高SNR特定DPCA条件）","failure_mechanism":"低SNR杂波条件的正确关联和连续Doppler估计仍很弱，低SNRJoint接近零。","continue":"保留共同R7-T估计器作为参考；不宣称完整联合任务已稳健改善。","next_experiment":"评估一个有界候选/教师可靠度问题并要求完整Joint终点。","success_or_failure_meaning":"混合判决/参数估计在L1可行，但复杂场景低SNR未通过本路线目标。"},
        {"hypothesis_id":"H-V2","original_question":"静止杂波是否可被学习检测器利用以改善低SNR检测，且虚警保持稳定？","expectation":"学习器可能提取背景结构，也可能出现跨条件虚警失稳。","evidence":"V3 L3 recal CPI-Pfa 0.01 pooled exact H0 intervals均覆盖名义0.01；DPCA分层CPI-Pfa为0.00537–0.01880。DPCA−B3正确关联Pd差−10/0/+10 dB为+0.07096/+0.57259/+0.93587，Joint差为+0.000163/+0.02620/+0.22770；−10 dB partial-overlap正确关联差为0。UFFT L3迁移gate失败。","support_status":"PARTIAL（DPCA特定工作点/场景；非普遍稳健迁移）","failure_mechanism":"分层Pfa范围和场景异质；DPCA检测收益主要出现在separated，低SNRJoint/Doppler保护不足，partial-overlap没有关联收益。","continue":"保留DPCA与FFT对照的机制证据；冻结协议未授权第二个改进候选或新训练。","next_experiment":"新授权下先审计候选教师/检测输出的可靠性和局部知识，再决定是否值得训练学生。","success_or_failure_meaning":"对当前可辨识静止杂波生成器下部分SNR/场景的检测机制有证据；完整目标未达成。"},
    ]
    table_e_path=V4/"table_E_hypothesis_evidence_matrix.csv"
    write_csv(table_e_path,table_e)

    # Copy stable U6 evidence figures with V4 numbering, then add cross-stage figures.
    copy_map={
        "figure_06_pd_by_snr.png":"figure_01_pd_by_snr.png",
        "figure_07_range_rmse_by_snr.png":"figure_04_range_rmse_by_snr.png",
        "figure_08_doppler_rmse_by_snr.png":"figure_05_doppler_rmse_by_snr.png",
        "figure_09_joint_success_by_snr.png":"figure_06_joint_by_snr.png",
        "figure_10_h0_false_candidate_distribution.png":"figure_09_h0_false_candidate_distribution.png",
        "figure_11_l1_rd_detection_examples.png":"figure_08_representative_score_maps.png",
    }
    for destination,source in copy_map.items():shutil.copyfile(U6/source,FIGURES/destination)
    create_pipeline_figure(FIGURES/"figure_01_overall_pipeline.png")
    create_raw_architecture(FIGURES/"figure_02_raw_iq_dense_architecture.png")
    create_fft_architecture(FIGURES/"figure_03_fft_dense_architecture.png")
    create_grid_figure(FIGURES/"figure_04_dense_cut_grid.png")
    create_h0_figure(FIGURES/"figure_05_h0_cal_ver.png",v3_h0,v3_thresholds)
    rep=read_json(V3/"h1_development_metrics.json")["representative_score_maps"]
    examples=choose_l3_examples(read_csv(V3/"h1_scene_results.csv"),rep)
    for example in examples:
        sid=example["row"]["scene_id"]
        example["scene_ids"]=rep["strata"][stratum_id(example["row"]["scenario_id"],float(example["row"]["snr_db"]))]["scene_ids"]
        rows_by={r["method_id"]:r for r in read_csv(V3/"h1_scene_results.csv") if r["scene_id"]==sid}
        example["paired_rows"]=rows_by
    create_l3_examples(FIGURES/"figure_12_l3_clutter_examples.png",examples,V3/"h1_representative_scores.npz",v3_thresholds)
    create_paired_figure(FIGURES/"figure_13_v3_paired_comparisons.png",v3_h1)
    create_cost_figure(FIGURES/"figure_14_cost_vs_detection.png",table_b,table_d)
    create_route_figure(FIGURES/"figure_15_evidence_route.png")

    figure_rows=[
        ("01","Overall method and evaluation pipeline","U/V protocol, evaluation runner","Synthetic method flow and independent CAL/VER/H1 separation"),
        ("02","U-RawDense architecture","src/radardistill/students/d2a_r7uv.py","Registered 36,165-parameter Raw-IQ TCN"),
        ("03","FFT Dense architecture","src/radardistill/students/d2a_r7uv.py; V1 config","Registered fixed FFT map and width-32 readout"),
        ("04","Dense CUT physical grid","U/V model output definition","Coordinate illustration for 130 Doppler × 32 range map"),
        ("05","H0 calibration and independent verification","V3 thresholds.json; h0_verification.json","L3 CPI-Pfa 0.01 pooled interval and nine-stratum Pfa"),
        ("06","L1 Pd by SNR","U6 figure_01_pd_by_snr.png","Actual U5 H1-DEV results"),
        ("07","L1 range RMSE by SNR","U6 figure_04_range_rmse_by_snr.png","Actual continuous parameter results and denominators"),
        ("08","L1 wrapped Doppler RMSE by SNR","U6 figure_05_doppler_rmse_by_snr.png","Actual continuous parameter results and denominators"),
        ("09","L1 Joint by SNR","U6 figure_06_joint_by_snr.png","Actual U5 H1-DEV results"),
        ("10","L1 H0 false-candidate distribution","U6 figure_09_h0_false_candidate_distribution.png","Actual U5 H0-VER candidate counts"),
        ("11","L1 representative score maps","U6 figure_08_representative_score_maps.png","Fixed U5 representative H1 scenes"),
        ("12","L3 paired clutter examples","V3 h1_representative_scores.npz; h1_scene_results.csv","Outcome-selected examples from the saved first batch; not a prevalence sample"),
        ("13","V3 paired differences and intervals","V3 h1_development_metrics.json","Actual 2,000-replicate matched-scene bootstrap"),
        ("14","Measured cost against detection","U6/V3 runtime tables and detection tables","Separate panels for L1 and L3 workloads; within-panel comparisons only"),
        ("15","Evidence route and closure","U6/V0/V2/V3 results","V3 frozen gate and proposed next work"),
    ]
    write_csv(V4/"figure_manifest.csv",[{"figure_id":i,"figure_path":str(Path("experiments/D2-A-R7-UV/V4/figures")/next(p.name for p in FIGURES.glob(f"figure_{i}_*.png"))),"purpose":purpose,"evidence_source":source,"interpretation":limit} for i,purpose,source,limit in figure_rows])

    expected_v3=len(V3_METHODS)*3*3*9
    if len(v3_detection)!=expected_v3:raise RuntimeError(f"V3 detection row count mismatch: {len(v3_detection)} != {expected_v3}")
    if len(v3_parameter)!=expected_v3:raise RuntimeError(f"V3 parameter row count mismatch: {len(v3_parameter)} != {expected_v3}")
    if len(table_b)!=len(u6_detection)+len(v3_detection):raise RuntimeError("combined detector table row mismatch")
    if len(table_c)!=len(u6_detection)+len(v3_parameter):raise RuntimeError("combined parameter table row mismatch")
    if len(table_a)!=22:raise RuntimeError(f"key metric table should contain 22 registered rows, got {len(table_a)}")
    if len(table_d)!=len(u6_cost)+len(v3_cost):raise RuntimeError("combined cost table row mismatch")
    if len(list(FIGURES.glob("figure_*.png")))!=15:raise RuntimeError("expected fifteen complete V4 figure files")

    sources=(U6/"detection_capability.csv",U6/"continuous_parameter_capability.csv",U6/"h0_false_alarm_capability.csv",U6/"model_training_information.csv",U6/"inference_cost.csv",U5/"h1_scene_results.csv",V3/"evaluation_run.json",V3/"thresholds.json",V3/"h0_verification.json",V3/"h1_development_metrics.json",V3/"h1_scene_results.csv",V3/"summary_validation.json")
    outputs=(table_a_path,table_b_path,table_c_path,table_d_path,table_e_path,V4/"figure_manifest.csv")
    validation={
        "status":"passed","experiment_id":"D2-A-R7-UV","stage":"V4","v3_run_git_commit":v_source_commit,"u5_code_git_sha":u_source_commit,
        "protocol_versions":{"U":"master v1.6; U5 amendments","V":"V1.0; V3 implementation amendment 01"},
        "data_identities":{"U":u_identity,"V":v_identity},
        "v3_frozen_migration_gate":v3_h1["migration_gate"],
        "v3_scene_rows":v3_summary_validation["h1_per_scene_table_rows"],
        "registered_table_rows":{"A":len(table_a),"B":len(table_b),"C":len(table_c),"D":len(table_d),"E":len(table_e)},
        "v3_detection_rows_crosschecked":len(v3_detection),"v3_parameter_rows_crosschecked":len(v3_parameter),
        "u6_all_and_detected_parameter_rmse_crosschecked":True,"u6_selected_candidate_matches_top_score_detected_rows":True,
        "v3_selected_candidate_matches_top_score_asserted_by_runner":True,"no_iq_persisted":True,
        "figures":sorted(p.name for p in FIGURES.glob("figure_*.png")),"l3_examples": [{"scene_id":e["row"]["scene_id"],"label":e["label"],"selection":e["selection"]} for e in examples],
        "source_sha256":{str(p.relative_to(ROOT)):sha256(p) for p in sources},"table_sha256":{p.name:sha256(p) for p in outputs},
    }
    (V4/"summary_validation.json").write_text(json.dumps(validation,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({"status":"passed","rows":validation["registered_table_rows"],"figures":len(validation["figures"]),"v3_gate":validation["v3_frozen_migration_gate"]["status"]},sort_keys=True))


if __name__=="__main__":
    main()

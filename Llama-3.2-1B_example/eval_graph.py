# eval_graph.py
# Robust parser for "one metric per line" text, generating 9 charts:
# 3 (ARC) + 3 (MMLU) line charts with 95% CI (y=15..30), 1 bar (ARC+MMLU),
# 2 heatmaps (ARC, MMLU). Pure matplotlib (no seaborn).

import re
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================
# CLI
# =========================
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=Path("acc_summary_2025.txt"),
                    help="input text file, lines like 'unsigned_i6_f2 (mmlu): 0.273821'")
    ap.add_argument("--outdir", type=Path, default=Path("./figs"),
                    help="directory to save figures & summary")
    ap.add_argument("--preview", type=int, default=10,
                    help="print first N lines for diagnostics")
    ap.add_argument("--ymin", type=float, default=15.0, help="y-axis min (%) for line/bar plots")
    ap.add_argument("--ymax", type=float, default=30.0, help="y-axis max (%) for line/bar plots")
    return ap.parse_args()


# =========================
# Utils
# =========================
def grouped_stats(series: pd.Series):
    """mean, std, n, 95% CI；n<=1 時 CI=0。"""
    s = pd.to_numeric(series, errors="coerce").dropna()
    mean = s.mean()
    std = s.std(ddof=1)
    n = s.count()
    ci = 1.96 * (std / np.sqrt(n)) if n > 1 and np.isfinite(std) else 0.0
    return float(mean), float(std if np.isfinite(std) else 0.0), int(n), float(ci if np.isfinite(ci) else 0.0)


def _normalize_metric_name(name: str):
    """把別名對齊到 arc25 / mmlu。"""
    name = str(name).strip().lower()
    if any(k in name for k in ["arc", "arc25", "arc_challenge", "arc challenge", "arc-25", "arc25shots"]):
        return "arc25"
    if any(k in name for k in ["mmlu", "mmlu5", "mmlu-5", "mmlu_5shots", "mmlu 5shots"]):
        return "mmlu"
    return name


# =========================
# Plotting
# =========================
def plot_qtype_metric(df: pd.DataFrame, metric: str, qtype: str, outpath: Path, ymin: float, ymax: float):
    """折線 + 95% CI（x=int_bits，y=Accuracy%）。"""
    sub = df[(df["qtype"] == qtype) & (df["metric"] == metric)]
    if sub.empty:
        print(f"[warn] no rows for {metric} / {qtype}, skip.")
        return

    grp = sub.groupby("int_bits")["value_pct"]
    xs, means, cis = [], [], []
    for k in sorted(grp.groups.keys()):
        s = grp.get_group(k)
        mean, std, n, ci = grouped_stats(s)
        xs.append(float(k)); means.append(mean); cis.append(ci)

    if not xs:
        print(f"[warn] not enough data for CI plot: {metric} / {qtype}")
        return

    xs = np.array(xs, dtype=np.float64)
    means = np.array(means, dtype=np.float64)
    cis = np.array(cis, dtype=np.float64)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(xs, means, marker="o", linewidth=2)
    ax.fill_between(xs, means - cis, means + cis, alpha=0.22)

    ax.set_title(f"{metric.upper()} vs int_bits ({qtype})", fontsize=16)
    ax.set_xlabel("int_bits", fontsize=14)
    ax.set_ylabel(f"{metric.upper()} Accuracy (%)", fontsize=14)
    ax.tick_params(axis="both", labelsize=12)
    ax.set_ylim(ymin, ymax)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def heatmap_metric(df: pd.DataFrame, metric: str, outpath: Path):
    """(int_bits x frac_bits) 的平均 heatmap。"""
    sub = df[df["metric"] == metric]
    if sub.empty:
        print(f"[warn] no rows for heatmap {metric}, skip.")
        return

    pivot = sub.pivot_table(index="int_bits", columns="frac_bits", values="value_pct", aggfunc="mean")
    if pivot.empty:
        print(f"[warn] pivot empty for {metric} heatmap.")
        return

    pivot = pivot.sort_index().sort_index(axis=1)
    mat = pivot.values.astype(np.float64)

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(mat, aspect="auto")
    ax.set_xticks(np.arange(mat.shape[1]))
    ax.set_yticks(np.arange(mat.shape[0]))
    ax.set_xticklabels(pivot.columns.tolist(), fontsize=12)
    ax.set_yticklabels(pivot.index.tolist(), fontsize=12)
    ax.set_xlabel("frac_bits", fontsize=14)
    ax.set_ylabel("int_bits", fontsize=14)
    ax.set_title(f"{metric.upper()} Accuracy Heatmap", fontsize=16)

    # 數值標註
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(im, ax=ax, label=f"{metric.upper()} (%)")
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


# =========================
# Summary stats
# =========================
def print_summary_stats(df_long: pd.DataFrame, metric_want: str, sink=None):
    """印出/寫出 Max/Min/Median（含 qtype/int/frac）。若無可用數值，會印診斷。"""
    metric_std = _normalize_metric_name(metric_want)

    header = "\n" + "="*40 + f"\n   {metric_std.upper()} Summary Statistics\n" + "="*40
    print(header)
    if sink is not None:
        sink.write(header + "\n")

    metrics_list = sorted(df_long["metric"].astype(str).unique())
    diag = f"[diagnostic] metrics in df: {metrics_list}"
    print(diag)
    if sink is not None:
        sink.write(diag + "\n")

    sub = df_long[df_long["metric"] == metric_std].copy()
    if sub.empty:
        msg = f"⚠️ No rows matched metric='{metric_std}'."
        print(msg);  sink and sink.write(msg + "\n")
        return

    sub["value_pct"] = pd.to_numeric(sub["value_pct"], errors="coerce")
    sub = sub[np.isfinite(sub["value_pct"].values)]
    if sub.empty:
        msg = "⚠️ All values for this metric are NaN/inf. Check parsing/percentage conversion earlier."
        print(msg);  sink and sink.write(msg + "\n")
        return

    idx_max = sub["value_pct"].idxmax()
    idx_min = sub["value_pct"].idxmin()
    median_val = float(sub["value_pct"].median())
    idx_med = (sub["value_pct"] - median_val).abs().idxmin()

    row_max = sub.loc[idx_max]
    row_min = sub.loc[idx_min]
    row_med = sub.loc[idx_med]

    out_lines = [
        f"🔼 Max   : {row_max['value_pct']:.2f}% (qtype={row_max['qtype']}, int_bits={row_max['int_bits']}, frac_bits={row_max['frac_bits']})",
        f"🔽 Min   : {row_min['value_pct']:.2f}% (qtype={row_min['qtype']}, int_bits={row_min['int_bits']}, frac_bits={row_min['frac_bits']})",
        f"➖ Median: ~{median_val:.2f}% (closest → qtype={row_med['qtype']}, int_bits={row_med['int_bits']}, frac_bits={row_med['frac_bits']}, value={row_med['value_pct']:.2f}%)"
    ]
    for line in out_lines:
        print(line);  sink and sink.write(line + "\n")


# =========================
# Main
# =========================
def main():
    args = parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"cannot find: {args.input.resolve()}")

    raw_lines = [ln.strip() for ln in args.input.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]

    # 診斷預覽
    print("=== Preview first lines ===")
    for i, s in enumerate(raw_lines[:args.preview], 1):
        print(f"{i:02d}: {s}")
    print("==========================\n")

    # 解析："<qtype>_i<int>_f<frac> (mmlu|arc25): <float>"
    norm = lambda s: re.sub(r"[,\t]+", " ", s).strip()
    line_re = re.compile(r"(?P<model>\S+)\s*\(\s*(?P<metric>mmlu|arc25)\s*\)\s*:\s*(?P<val>-?\d+(?:\.\d+)?)",
                         re.IGNORECASE)
    q_re = re.compile(r"(afloat|signed|unsigned).*?i(\d+).*?f(\d+)", re.IGNORECASE)

    rows = []
    for s in raw_lines:
        s2 = norm(s)
        m = line_re.search(s2)
        if not m:
            continue
        model = m.group("model")
        metric = _normalize_metric_name(m.group("metric"))
        val = float(m.group("val"))

        qm = q_re.search(model)
        if not qm:
            continue
        qtype = qm.group(1).lower()
        i_bits = int(qm.group(2))
        f_bits = int(qm.group(3))
        rows.append((model, qtype, i_bits, f_bits, metric, val))

    if not rows:
        raise RuntimeError("No rows parsed. Expect lines like '<qtype>_i<int>_f<frac> (mmlu|arc25): <float>'")

    df = pd.DataFrame(rows, columns=["model", "qtype", "int_bits", "frac_bits", "metric", "value"])
    # 同一組重複 → 平均
    df = df.groupby(["qtype", "int_bits", "frac_bits", "metric"], as_index=False)["value"].mean()

    # 比例轉百分比
    max_v = float(df["value"].max())
    df["value_pct"] = df["value"] * (100.0 if max_v <= 1.0 else 1.0)

    # outdir
    args.outdir.mkdir(parents=True, exist_ok=True)

    # 6 張折線 + 95% CI（ARC/MMLU x 3 qtypes）
    for metric in ["arc25", "mmlu"]:
        for qt in ["afloat", "signed", "unsigned"]:
            out = args.outdir / f"{metric}_{qt}_intbits_CI.png"
            plot_qtype_metric(df, metric, qt, out, ymin=args.ymin, ymax=args.ymax)

    # 平均長條圖（ARC & MMLU）
    bar_src = df.pivot_table(index="qtype", columns="metric", values="value_pct", aggfunc="mean").reindex(
        ["afloat", "signed", "unsigned"]
    )
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(bar_src.index), dtype=np.float64)
    w = 0.35
    arc_vals = bar_src.get("arc25", pd.Series([np.nan]*len(bar_src), index=bar_src.index)).values
    mmlu_vals = bar_src.get("mmlu",  pd.Series([np.nan]*len(bar_src), index=bar_src.index)).values

    ax.bar(x - w/2, arc_vals, width=w, label="ARC")
    ax.bar(x + w/2, mmlu_vals, width=w, label="MMLU")
    ax.set_xticks(x)
    ax.set_xticklabels(bar_src.index.tolist(), fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=14)
    ax.set_title("Average Accuracy by Quantization Type", fontsize=16)
    ax.tick_params(axis="y", labelsize=12)
    ax.set_ylim(args.ymin, args.ymax)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.outdir / "avg_bar_arc_mmlu.png", dpi=200)
    plt.close(fig)

    # Heatmaps（ARC / MMLU）
    heatmap_metric(df, "arc25", args.outdir / "heatmap_arc.png")
    heatmap_metric(df, "mmlu",  args.outdir / "heatmap_mmlu.png")

    print("\n✅ Done. Images saved to:", args.outdir.resolve())
    for p in sorted(args.outdir.glob("*.png")):
        print(" -", p.name)

    # Summary（印到螢幕 & 寫檔）
    summary_path = args.outdir / "summary_stats.txt"
    with open(summary_path, "w", encoding="utf-8") as fp:
        print_summary_stats(df, "arc25", sink=fp)
        print_summary_stats(df, "mmlu",  sink=fp)
    # 同時印在 console
    print_summary_stats(df, "arc25")
    print_summary_stats(df, "mmlu")
    print(f"\ Summary written to: {summary_path}")


if __name__ == "__main__":
    main()

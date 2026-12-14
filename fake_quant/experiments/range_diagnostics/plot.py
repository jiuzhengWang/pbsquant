"""Generate violin plots and per-layer summary CSV from collected range factors.

Inputs: one or more `range_factors_{dataset}.npz` produced by collect.py.
Outputs (per dataset):
  range_diagnostics_{dataset}.pdf / .png : two-panel violin plot
  summary_{dataset}.csv                  : per-layer (median, IQR, p99) for
                                           R_full / R_worst / R_avg and ratios
And a combined summary across all datasets.
"""

import argparse
import os
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


sns.set_theme(context="paper", style="whitegrid", font_scale=1.0)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="One or more range_factors_*.npz files",
    )
    parser.add_argument("--outdir", required=True)
    parser.add_argument(
        "--violin_layers_step",
        type=int,
        default=1,
        help="Plot every k-th layer (1 = all layers). Use larger k if 32 looks crowded.",
    )
    return parser.parse_args()


def _load_npz(path: str) -> dict:
    z = np.load(path, allow_pickle=True)
    meta = z["meta"].item()
    return {
        "R_full": z["R_full"],  # [L, N, T]
        "R_worst": z["R_worst"],
        "R_avg": z["R_avg"],
        "meta": meta,
    }


def _per_layer_stats(arr: np.ndarray) -> pd.DataFrame:
    """arr: [L, N, T] → DataFrame with one row per layer."""
    L = arr.shape[0]
    flat = arr.reshape(L, -1)
    return pd.DataFrame(
        {
            "median": np.median(flat, axis=1),
            "p25": np.percentile(flat, 25, axis=1),
            "p75": np.percentile(flat, 75, axis=1),
            "p99": np.percentile(flat, 99, axis=1),
            "mean": flat.mean(axis=1),
        }
    )


def write_summary(data: dict, dataset: str, outdir: str) -> pd.DataFrame:
    L = data["R_full"].shape[0]
    R_full = data["R_full"].reshape(L, -1)
    R_worst = data["R_worst"].reshape(L, -1)
    R_avg = data["R_avg"].reshape(L, -1)
    ratio_avg = R_avg / np.maximum(R_full, 1e-12)
    ratio_worst = R_worst / np.maximum(R_full, 1e-12)

    rows = []
    for li in range(L):
        rows.append(
            dict(
                dataset=dataset,
                layer=li,
                R_full_median=np.median(R_full[li]),
                R_full_p25=np.percentile(R_full[li], 25),
                R_full_p75=np.percentile(R_full[li], 75),
                R_full_p99=np.percentile(R_full[li], 99),
                R_avg_median=np.median(R_avg[li]),
                R_avg_p25=np.percentile(R_avg[li], 25),
                R_avg_p75=np.percentile(R_avg[li], 75),
                R_avg_p99=np.percentile(R_avg[li], 99),
                R_worst_median=np.median(R_worst[li]),
                R_worst_p25=np.percentile(R_worst[li], 25),
                R_worst_p75=np.percentile(R_worst[li], 75),
                R_worst_p99=np.percentile(R_worst[li], 99),
                ratio_avg_median=np.median(ratio_avg[li]),
                ratio_avg_p25=np.percentile(ratio_avg[li], 25),
                ratio_avg_p75=np.percentile(ratio_avg[li], 75),
                ratio_avg_p99=np.percentile(ratio_avg[li], 99),
                ratio_worst_median=np.median(ratio_worst[li]),
                ratio_worst_p25=np.percentile(ratio_worst[li], 25),
                ratio_worst_p75=np.percentile(ratio_worst[li], 75),
                ratio_worst_p99=np.percentile(ratio_worst[li], 99),
            )
        )
    df = pd.DataFrame(rows)
    csv_path = os.path.join(outdir, f"summary_{dataset}.csv")
    df.to_csv(csv_path, index=False, float_format="%.6g")
    print(f"[plot] wrote {csv_path}")
    return df


def _build_long_form(
    R_avg: np.ndarray, R_worst: np.ndarray, R_full: np.ndarray, layer_step: int = 1
) -> pd.DataFrame:
    """Convert [L, N, T] arrays → long DataFrame for seaborn violin."""
    L, N, T = R_avg.shape
    layer_idx_full = np.broadcast_to(np.arange(L)[:, None, None], R_avg.shape).reshape(
        -1
    )
    ratio_avg = (R_avg / np.maximum(R_full, 1e-12)).reshape(-1)
    ratio_worst = (R_worst / np.maximum(R_full, 1e-12)).reshape(-1)

    df = pd.DataFrame(
        {
            "layer": layer_idx_full,
            "ratio_avg": ratio_avg,
            "ratio_worst": ratio_worst,
        }
    )
    if layer_step > 1:
        df = df[df["layer"] % layer_step == 0]
    return df


def plot_one_dataset(data: dict, dataset: str, outdir: str, layer_step: int):
    df = _build_long_form(
        data["R_avg"], data["R_worst"], data["R_full"], layer_step=layer_step
    )

    # Hard caps for display; outlier counts reported in subtitle.
    YMAX_AVG = 1.5
    YMAX_WORST = 4.0
    over_avg = (df["ratio_avg"] > YMAX_AVG).sum()
    over_worst = (df["ratio_worst"] > YMAX_WORST).sum()
    n_total = len(df)
    pct_over_avg = 100.0 * over_avg / n_total
    pct_over_worst = 100.0 * over_worst / n_total

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))

    # Panel (a): R_avg / R_full
    ax = axes[0]
    df_a = df.assign(ratio_avg=df["ratio_avg"].clip(upper=YMAX_AVG))
    sns.violinplot(
        data=df_a,
        x="layer",
        y="ratio_avg",
        ax=ax,
        cut=0,
        inner="quartile",
        linewidth=0.6,
        color="#55A868",
        density_norm="width",
    )
    ax.axhline(
        1.0,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label=r"$R_{\mathrm{avg}}/R_{\mathrm{full}} = 1$",
    )
    ax.set_xlabel("Layer index")
    ax.set_ylabel(r"$R_{\mathrm{avg}} / R_{\mathrm{full}}$")
    ax.set_title(
        f"(a) Per-block weighted average vs. full rotation [{dataset}]\n"
        f"outliers above {YMAX_AVG}: {pct_over_avg:.2f}%"
    )
    ax.legend(loc="upper right")
    ax.set_ylim(0, YMAX_AVG)

    # Panel (b): R_worst / R_full
    ax = axes[1]
    df_b = df.assign(ratio_worst=df["ratio_worst"].clip(upper=YMAX_WORST))
    sns.violinplot(
        data=df_b,
        x="layer",
        y="ratio_worst",
        ax=ax,
        cut=0,
        inner="quartile",
        linewidth=0.6,
        color="#C44E52",
        density_norm="width",
    )
    ax.axhline(
        1.0,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=r"$R_{\mathrm{worst}}/R_{\mathrm{full}} = 1$",
    )
    ax.set_xlabel("Layer index")
    ax.set_ylabel(r"$R_{\mathrm{worst}} / R_{\mathrm{full}}$")
    ax.set_title(
        f"(b) Worst-block vs. full rotation [{dataset}]\n"
        f"outliers above {YMAX_WORST}: {pct_over_worst:.2f}%"
    )
    ax.legend(loc="upper right")
    ax.set_ylim(0, YMAX_WORST)

    # Tick density: every 4 layers
    for ax in axes:
        ticks = [t for t in ax.get_xticks() if int(t) % 4 == 0]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(int(t)) for t in ticks])

    plt.tight_layout()
    pdf_path = os.path.join(outdir, f"range_diagnostics_{dataset}.pdf")
    png_path = os.path.join(outdir, f"range_diagnostics_{dataset}.png")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] wrote {pdf_path}")
    print(f"[plot] wrote {png_path}")
    print(
        f"[plot:{dataset}] clipped: ratio_avg>{YMAX_AVG}={over_avg}/{n_total} "
        f"({pct_over_avg:.2f}%), ratio_worst>{YMAX_WORST}={over_worst}/{n_total} "
        f"({pct_over_worst:.2f}%)"
    )


def write_combined_summary(per_dataset: List[Tuple[str, pd.DataFrame]], outdir: str):
    if len(per_dataset) <= 1:
        return
    combined = pd.concat(
        [df.assign(dataset=name) for name, df in per_dataset], ignore_index=True
    )
    out = os.path.join(outdir, "summary_combined.csv")
    combined.to_csv(out, index=False, float_format="%.6g")
    print(f"[plot] wrote {out}")


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    per_dataset: List[Tuple[str, pd.DataFrame]] = []
    for path in args.inputs:
        data = _load_npz(path)
        dataset = data["meta"].get("dataset", os.path.basename(path).split(".")[0])
        print(
            f"\n[plot] loaded {path}: shape {data['R_full'].shape}, dataset={dataset}"
        )
        df = write_summary(data, dataset, args.outdir)
        per_dataset.append((dataset, df))
        plot_one_dataset(data, dataset, args.outdir, args.violin_layers_step)

    write_combined_summary(per_dataset, args.outdir)

    # Print headline for paper text.
    print("\n[plot] HEADLINE NUMBERS (overall median, IQR over all layers/tokens):")
    for name, df in per_dataset:
        m_avg = df["ratio_avg_median"].median()
        m_worst = df["ratio_worst_median"].median()
        print(
            f"  [{name}] median R_avg/R_full = {m_avg:.4f}  |  median R_worst/R_full = {m_worst:.4f}"
        )


if __name__ == "__main__":
    main()

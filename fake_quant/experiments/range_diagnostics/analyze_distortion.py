import argparse
import csv
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


METHODS = ("QR", "PBR", "PBS")
RATIO_KEYS = ("PBS_QR", "PBR_QR")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--prefix", default="distortion")
    return parser.parse_args()


def _per_layer_token_median_ratios(arrays, numerator, denominator):
    numerator = arrays[numerator]
    denominator = arrays[denominator]
    output = []
    for layer in range(numerator.shape[0]):
        num = numerator[layer].reshape(-1)
        den = denominator[layer].reshape(-1)
        valid = (den > 1e-30) & np.isfinite(num) & np.isfinite(den)
        output.append(float(np.median(num[valid] / den[valid])))
    return np.asarray(output)


def _orders(arrays, prefix, layer):
    values = {method: float(arrays[f"{prefix}_{method}"][layer].mean()) for method in METHODS}
    return tuple(sorted(METHODS, key=lambda method: values[method]))


def _correlations(layer_values):
    D = np.asarray([layer_values[layer][method][0] for layer in layer_values for method in METHODS])
    E = np.asarray([layer_values[layer][method][1] for layer in layer_values for method in METHODS])
    positive = (D > 0) & (E > 0)
    return {
        "pearson": float(stats.pearsonr(D, E).statistic),
        "spearman": float(stats.spearmanr(D, E).statistic),
        "log_pearson": float(stats.pearsonr(np.log(D[positive]), np.log(E[positive])).statistic),
        "log_points": int(positive.sum()),
        "total_points": int(D.size),
    }


def _ratio_summary(ratios, arrays, numerator, denominator):
    per_layer = ratios[numerator]
    num = arrays[numerator].reshape(-1)
    den = arrays[denominator].reshape(-1)
    valid = (den > 1e-30) & np.isfinite(num) & np.isfinite(den)
    return {
        "median_of_per_layer_medians": float(np.median(per_layer)),
        "overall_token_median": float(np.median(num[valid] / den[valid])),
    }


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    z = np.load(args.input, allow_pickle=True)
    meta = z["meta"].item()
    arrays = {key: z[key] for key in ("D_QR", "D_PBR", "D_PBS", "E_QR", "E_PBR", "E_PBS")}
    num_layers = arrays["D_QR"].shape[0]

    layer_values = {
        layer: {
            method: (
                float(arrays[f"D_{method}"][layer].mean()),
                float(arrays[f"E_{method}"][layer].mean()),
            )
            for method in METHODS
        }
        for layer in range(num_layers)
    }
    surrogate_orders = [_orders(arrays, "D", layer) for layer in range(num_layers)]
    measured_orders = [_orders(arrays, "E", layer) for layer in range(num_layers)]
    order_matches = [d == e for d, e in zip(surrogate_orders, measured_orders)]

    ratios = {
        "D_PBS": _per_layer_token_median_ratios(arrays, "D_PBS", "D_QR"),
        "E_PBS": _per_layer_token_median_ratios(arrays, "E_PBS", "E_QR"),
        "D_PBR": _per_layer_token_median_ratios(arrays, "D_PBR", "D_QR"),
        "E_PBR": _per_layer_token_median_ratios(arrays, "E_PBR", "E_QR"),
    }

    target_order = ("PBS", "QR", "PBR")
    summary = {
        "meta": meta,
        "correlations_96_layer_method_pairs": _correlations(layer_values),
        "exact_three_method_order_match": {
            "count": int(sum(order_matches)),
            "layers": num_layers,
            "rate": float(np.mean(order_matches)),
        },
        "full_chain_PBS_QR_PBR": {
            "surrogate_layers": int(sum(order == target_order for order in surrogate_orders)),
            "measured_layers": int(sum(order == target_order for order in measured_orders)),
        },
        "pairwise_measured_ordering": {
            "PBS_lt_QR": int(sum(measured_orders[layer].index("PBS") < measured_orders[layer].index("QR") for layer in range(num_layers))),
            "PBS_lt_PBR": int(sum(measured_orders[layer].index("PBS") < measured_orders[layer].index("PBR") for layer in range(num_layers))),
            "QR_lt_PBR": int(sum(measured_orders[layer].index("QR") < measured_orders[layer].index("PBR") for layer in range(num_layers))),
        },
        "PBS_over_QR": {
            "surrogate": _ratio_summary(ratios, arrays, "D_PBS", "D_QR"),
            "measured": _ratio_summary(ratios, arrays, "E_PBS", "E_QR"),
        },
        "PBR_over_QR": {
            "surrogate": _ratio_summary(ratios, arrays, "D_PBR", "D_QR"),
            "measured": _ratio_summary(ratios, arrays, "E_PBR", "E_QR"),
        },
    }

    json_path = os.path.join(args.outdir, f"{args.prefix}_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    csv_path = os.path.join(args.outdir, f"{args.prefix}_per_layer.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fields = ["layer"]
        for prefix in ("D", "E"):
            fields.extend(f"{prefix}_{method}_mean" for method in METHODS)
        fields.extend(["D_PBS_QR_median", "E_PBS_QR_median", "D_PBR_QR_median", "E_PBR_QR_median"])
        fields.extend(["surrogate_order", "measured_order", "order_match"])
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for layer in range(num_layers):
            row = {"layer": layer}
            for prefix in ("D", "E"):
                for method in METHODS:
                    row[f"{prefix}_{method}_mean"] = float(arrays[f"{prefix}_{method}"][layer].mean())
            row.update(
                D_PBS_QR_median=ratios["D_PBS"][layer],
                E_PBS_QR_median=ratios["E_PBS"][layer],
                D_PBR_QR_median=ratios["D_PBR"][layer],
                E_PBR_QR_median=ratios["E_PBR"][layer],
                surrogate_order="<".join(surrogate_orders[layer]),
                measured_order="<".join(measured_orders[layer]),
                order_match=order_matches[layer],
            )
            writer.writerow(row)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = {"QR": "#4C72B0", "PBR": "#C44E52", "PBS": "#55A868"}
    ax = axes[0]
    positive_values = []
    for method in METHODS:
        D = arrays[f"D_{method}"].mean(axis=(1, 2))
        E = arrays[f"E_{method}"].mean(axis=(1, 2))
        ax.scatter(D, E, s=24, alpha=0.85, label=method, color=colors[method])
        positive_values.extend(D[D > 0].tolist())
        positive_values.extend(E[E > 0].tolist())
    lower = min(positive_values) * 0.7
    upper = max(positive_values) * 1.4
    ax.plot([lower, upper], [lower, upper], "k--", linewidth=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    ax.set_xlabel("Surrogate distortion D")
    ax.set_ylabel("Measured INT4 output error E")
    ax.legend()
    ax.set_title("Surrogate vs. measured distortion")

    ax = axes[1]
    for key, label, color, linestyle in [
        ("D_PBS", "D: PBS/QR", colors["PBS"], "-"),
        ("E_PBS", "E: PBS/QR", colors["PBS"], "--"),
        ("D_PBR", "D: PBR/QR", colors["PBR"], "-"),
        ("E_PBR", "E: PBR/QR", colors["PBR"], "--"),
    ]:
        ax.plot(np.arange(num_layers), ratios[key], linestyle, marker="o", markersize=3, label=label, color=color)
    ax.axhline(1.0, color="black", linewidth=1, linestyle=":")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Median token ratio")
    ax.set_title("Distortion ratios by layer")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, f"{args.prefix}_validation.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(args.outdir, f"{args.prefix}_validation.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[save] {json_path}")
    print(f"[save] {csv_path}")


if __name__ == "__main__":
    main()

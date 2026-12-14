# Range-Factor & Distortion Diagnostics (`fake_quant/experiments/range_diagnostics/`)

Token-level diagnostic suite validating the theoretical ordering of activation quantization range factors before `down_proj`:

$$R_{\mathrm{avg}}(\mathbf{x}) < R_{\mathrm{full}}(\mathbf{x}) \le R_{\mathrm{worst}}(\mathbf{x})$$

and measuring the correlation between the theoretical squared-range surrogate and exact layer-wise activation-induced output MSE (FP16 weights, symmetric INT4 activations; `collect_distortion.py` & `analyze_distortion.py`).

## Files

```text
compute_range_factors.py        # Core range-factor computation (R_full, R_worst, R_avg)
collect.py                      # Forward hook collector saving per-layer token-level .npz
plot.py                         # Violin plots & per-layer summary CSVs
compute_distortion.py           # Exact output MSE under PBS, QuaRot, and Naive block rotation
collect_distortion.py           # Collect surrogate-vs-measured distortion .npz
analyze_distortion.py           # Pearson / Spearman correlation & per-layer ordering checks
data_loaders.py                 # WikiText2 & C4 evaluation token loaders
test_compute_range_factors.py   # CPU unit & mathematical invariant tests
test_compute_distortion.py      # Unit tests for distortion computation
```

## Reproduce

```bash
# Run unit tests
python -m pytest fake_quant/experiments/range_diagnostics/test_compute_range_factors.py -v

# Collect Figure 3 range factors & distortion correlation on Llama-3.1-8B
bash scripts/reproduce/run_diagnostics.sh meta-llama/Llama-3.1-8B
```

On `meta-llama/Llama-3.1-8B` (WikiText2, $64 \times 2048$ tokens across 32 layers, $b=128$), the cross-layer medians are $R_{\mathrm{avg}}/R_{\mathrm{full}} = 0.410$ and $R_{\mathrm{worst}}/R_{\mathrm{full}} = 1.547$, and the surrogate-vs-measured output MSE correlation reaches Pearson $r = 0.9929$ / Spearman $\rho = 0.9552$ (PBS achieves the lowest distortion in 32/32 layers).

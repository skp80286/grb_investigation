"""ASCII tables for MultiNest / redback posterior summaries."""

from __future__ import annotations

import numpy as np


def format_dict_table(d, title="Parameters"):
    """Format a dictionary in a nice ASCII table format and return as string"""
    if not d:
        return "Empty dictionary"

    # Format values: floats use .4f, others as strings
    formatted_values = {}
    for key, value in d.items():
        if isinstance(value, float):
            formatted_values[key] = f"{value:.4f}"
        else:
            formatted_values[key] = str(value)

    # Find the maximum width for keys and formatted values
    max_key_width = max(len(str(k)) for k in d.keys())
    max_val_width = max(len(v) for v in formatted_values.values())

    # Set minimum column widths
    key_width = max(max_key_width, len("Parameter"))
    val_width = max(max_val_width, len("Value"))

    # Create the table
    border = "+" + "-" * (key_width + 2) + "+" + "-" * (val_width + 2) + "+"
    header = f"| {'Parameter':<{key_width}} | {'Value':<{val_width}} |"

    # Build table string
    lines = []
    lines.append(f"\n{title}")
    lines.append(border)
    lines.append(header)
    lines.append(border)

    for key, value in d.items():
        formatted_val = formatted_values[key]
        lines.append(f"| {str(key):<{key_width}} | {formatted_val:<{val_width}} |")

    lines.append(border)
    lines.append("")

    return "\n".join(lines)


def _prior_bounds(param, priors):
    """Return (low, high) for a free parameter, or None if fixed/missing."""
    prior_key = param
    if prior_key not in priors and param.startswith("log"):
        prior_key = param[3:]
    if prior_key not in priors:
        return None
    prior_info = priors[prior_key]
    if isinstance(prior_info, dict):
        low = prior_info.get("low")
        high = prior_info.get("high")
        if prior_info.get("prior_type") == "log_uniform" and param.startswith("log"):
            if isinstance(low, (int, float)) and isinstance(high, (int, float)):
                if low > 0 and high > 0:
                    low, high = np.log10(low), np.log10(high)
                else:
                    return None
    elif isinstance(prior_info, (list, tuple)) and len(prior_info) >= 2:
        low, high = prior_info[0], prior_info[1]
    else:
        return None
    if not isinstance(low, (int, float)) or not isinstance(high, (int, float)):
        return None
    if low == high:
        return None
    return float(low), float(high)


def analyze_parameter_constraints(
    samples,
    lnL,
    param_names,
    priors,
    *,
    n_bins=10,
    min_bin_count=20,
    edge_frac=0.03,
    flat_dlnL=1.0,
    tight_w68=0.20,
    moderate_w68=0.40,
):
    """Quantify how strongly each free parameter is constrained.

    Distinguishes a narrow *likelihood* peak from a *prior-volume* effect, using
    the same idea as the epsilon_B diagnosis: compare the profile max-lnL across
    bins with the width of the marginal posterior.

    Parameters
    ----------
    samples : (N, n_params) array
        Equal-weighted posterior samples (parameter columns only).
    lnL : (N,) array
        log-likelihood of each sample (last column of MultiNest
        ``post_equal_weights``).
    param_names : sequence of str
        Column names matching ``samples``.
    priors : dict
        ``{name: {"low": ..., "high": ...}}`` as used by the fit.

    Returns
    -------
    dict
        ``{param: info_dict}`` with keys ``w68``, ``w95``, ``dlnL``, ``edge``,
        ``label``, ``p16``, ``p50``, ``p84``, ``profile`` (list of bin summaries).
    """
    samples = np.asarray(samples, dtype=float)
    lnL = np.asarray(lnL, dtype=float).reshape(-1)
    if samples.ndim != 2 or samples.shape[0] != lnL.size:
        raise ValueError("samples and lnL shapes are incompatible")
    if len(param_names) != samples.shape[1]:
        raise ValueError("param_names length must match samples columns")

    n_samples = samples.shape[0]
    # Ignore sparsely sampled prior wings when scoring the profile.
    bin_count_cut = max(min_bin_count, int(0.005 * n_samples))

    out = {}
    for i, name in enumerate(param_names):
        bounds = _prior_bounds(name, priors)
        if bounds is None:
            continue
        lo, hi = bounds
        width = hi - lo
        if width <= 0:
            continue
        x = samples[:, i]
        p2p5, p16, p50, p84, p97p5 = np.percentile(x, [2.5, 16, 50, 84, 97.5])
        w68 = (p84 - p16) / width
        w95 = (p97p5 - p2p5) / width
        edge_lo = (p2p5 - lo) < edge_frac * width
        edge_hi = (hi - p97p5) < edge_frac * width

        # Profile: max lnL in equal bins over the prior range.
        edges = np.linspace(lo, hi, n_bins + 1)
        profile = []
        for j in range(n_bins):
            m = (x >= edges[j]) & (
                x < edges[j + 1] if j < n_bins - 1 else x <= edges[j + 1]
            )
            n = int(m.sum())
            if n < bin_count_cut:
                continue
            profile.append(
                {
                    "low": float(edges[j]),
                    "high": float(edges[j + 1]),
                    "n": n,
                    "max_lnL": float(lnL[m].max()),
                }
            )

        def _span(bins):
            if len(bins) >= 2:
                return float(
                    max(b["max_lnL"] for b in bins) - min(b["max_lnL"] for b in bins)
                )
            if len(bins) == 1:
                return 0.0
            return float("nan")

        # Table dlnL = profile span over well-populated prior bins.
        dlnL = _span(profile)
        bulk = [b for b in profile if b["high"] >= p2p5 and b["low"] <= p97p5]
        dlnL_bulk = _span(bulk) if bulk else dlnL

        # Mass near each prior edge (more informative than 95% CI touching).
        edge_mass_lo = float(np.mean(x <= lo + edge_frac * width))
        edge_mass_hi = float(np.mean(x >= hi - edge_frac * width))
        pile_lo = edge_mass_lo >= 0.10 or (edge_lo and p50 <= lo + 0.15 * width)
        pile_hi = edge_mass_hi >= 0.10 or (edge_hi and p50 >= hi - 0.15 * width)
        if pile_lo and pile_hi:
            edge = "<>"
        elif pile_lo:
            edge = "<"
        elif pile_hi:
            edge = ">"
        elif edge_lo or edge_hi:
            edge = "~"  # 95% CI reaches the bound, but mass is not piled there
        else:
            edge = "-"

        label = _constraint_label(
            w68=w68,
            dlnL=dlnL,
            pile_lo=pile_lo,
            pile_hi=pile_hi,
            flat_dlnL=flat_dlnL,
            tight_w68=tight_w68,
            moderate_w68=moderate_w68,
        )
        out[name] = {
            "prior_low": lo,
            "prior_high": hi,
            "p16": float(p16),
            "p50": float(p50),
            "p84": float(p84),
            "w68": float(w68),
            "w95": float(w95),
            "dlnL": dlnL,
            "dlnL_bulk": dlnL_bulk,
            "edge": edge,
            "edge_mass_lo": edge_mass_lo,
            "edge_mass_hi": edge_mass_hi,
            "label": label,
            "profile": profile,
        }
    return out


def _constraint_label(w68, dlnL, pile_lo, pile_hi, flat_dlnL, tight_w68, moderate_w68):
    """Short tag separating likelihood peaks from prior-volume effects.

    Narrow marginals (small w68) are constrained regardless of the flatness of
    the profile *inside* the peak. A flat profile across well-populated prior
    bins means the data do not prefer a value; any pile-up is then prior volume.
    """
    flat = np.isfinite(dlnL) and dlnL < flat_dlnL
    piled = pile_lo or pile_hi
    if w68 <= tight_w68:
        if piled and np.isfinite(dlnL) and dlnL >= 2.0:
            return "bound-limited"
        if flat and piled:
            return "volume+edge"
        return "tight"
    if flat:
        if piled:
            return "volume+edge"
        return "unconstrained"
    if piled and np.isfinite(dlnL) and dlnL >= 2.0:
        return "bound-limited"
    if w68 <= moderate_w68:
        return "moderate"
    if piled:
        return "weak+edge"
    return "weak"


def format_constraint_details(constraint_info):
    """Multi-line profile summary to print after the main table."""
    if not constraint_info:
        return ""
    lines = [
        "",
        "Constraint analysis (equal-weighted posterior):",
        "  w68  = (p84-p16) / prior width; small => narrow marginal.",
        "  dlnL = profile maxlnL span over well-populated prior bins;",
        "         small + broad marginal => prior-volume driven.",
        "  edge: < / > / <> = mass piled at bound; ~ = 95% CI touches without",
        "         pile-up; - = none.",
        "  labels: tight / moderate / weak from w68; unconstrained or",
        "          volume+edge when the profile is flat; bound-limited when",
        "          the likelihood pushes into a prior edge.",
        "",
    ]
    for name, info in constraint_info.items():
        dlnL = info["dlnL"]
        dlnL_str = f"{dlnL:.2f}" if np.isfinite(dlnL) else "n/a"
        dlnL_bulk = info.get("dlnL_bulk", float("nan"))
        dlnL_bulk_str = f"{dlnL_bulk:.2f}" if np.isfinite(dlnL_bulk) else "n/a"
        lines.append(
            f"  {name}: label={info['label']}  w68={info['w68']:.2f}  "
            f"dlnL={dlnL_str} (bulk {dlnL_bulk_str})  edge={info['edge']}  "
            f"68%=[{info['p16']:.3f}, {info['p84']:.3f}]"
        )
        if info["profile"]:
            bits = [
                f"[{b['low']:.2f},{b['high']:.2f}):n={b['n']},maxL={b['max_lnL']:.2f}"
                for b in info["profile"]
            ]
            # Keep the log readable: at most ~6 bins shown inline.
            if len(bits) > 6:
                step = int(np.ceil(len(bits) / 6))
                bits = bits[::step]
            lines.append("    profile: " + "  ".join(bits))
    lines.append("")
    return "\n".join(lines)


def format_parameters_table(median_params, rel_sigma_params, priors, constraint_info=None):
    """
    Format median parameters and priors as an ASCII table string.

    Parameters:
    -----------
    median_params : dict
        Dictionary with parameter names as keys and posterior median values as values
    rel_sigma_params : dict
        Dictionary with parameter names as keys and posterior relative sigma values as values
    priors : dict
        Dictionary with parameter names as keys and dict with 'low' and 'high' as values
    constraint_info : dict, optional
        Output of :func:`analyze_parameter_constraints`. When given, adds
        w68, dlnL, edge and constraint-label columns.

    Returns:
    --------
    str : Formatted ASCII table as a string
    """
    constraint_info = constraint_info or {}

    # Get all unique parameter names
    all_params = set(median_params.keys())
    all_params.update(priors.keys())

    # Filter out non-numeric parameters (like 'jetType')
    numeric_params = []
    for param in sorted(all_params):
        if param in median_params:
            value = median_params[param]
            if isinstance(value, (int, float)) or (
                isinstance(value, str)
                and value.replace(".", "").replace("-", "").isdigit()
            ):
                numeric_params.append(param)

    if not numeric_params:
        return "No numeric parameters found"

    # Calculate column widths
    param_width = max(max(len(str(p)) for p in numeric_params), len("Parameter"))
    prior_low_width = max(len("Prior - low"), 12)
    prior_high_width = max(len("Prior - high"), 12)
    median_width = max(len("Posterior Median"), 15)
    rel_sigma_width = max(len("Posterior Sigma(rel)"), 15)
    show_constraints = bool(constraint_info)
    w68_width = max(len("w68"), 5)
    dlnL_width = max(len("dlnL"), 5)
    edge_width = max(len("edge"), 4)
    label_width = max(
        [len("constraint")]
        + [len(constraint_info[p]["label"]) for p in constraint_info],
        default=len("constraint"),
    )

    # Create header
    header = (
        f"| {'Parameter':<{param_width}} | {'Prior - low':<{prior_low_width}} | "
        f"{'Prior - high':<{prior_high_width}} | {'Posterior Median':<{median_width}} | "
        f"{'Posterior Sigma(rel)':<{rel_sigma_width}} |"
    )
    border = (
        "+"
        + "-" * (param_width + 2)
        + "+"
        + "-" * (prior_low_width + 2)
        + "+"
        + "-" * (prior_high_width + 2)
        + "+"
        + "-" * (median_width + 2)
        + "+"
        + "-" * (rel_sigma_width + 2)
        + "+"
    )
    if show_constraints:
        header += (
            f" {'w68':<{w68_width}} | {'dlnL':<{dlnL_width}} | "
            f"{'edge':<{edge_width}} | {'constraint':<{label_width}} |"
        )
        border += (
            "-" * (w68_width + 2)
            + "+"
            + "-" * (dlnL_width + 2)
            + "+"
            + "-" * (edge_width + 2)
            + "+"
            + "-" * (label_width + 2)
            + "+"
        )

    # Build table string
    lines = []
    lines.append(border)
    lines.append(header)
    lines.append(border)

    # Build rows
    for param in numeric_params:
        bounds = _prior_bounds(param, priors)
        if bounds is None:
            # Keep old behaviour for fixed params: skip.
            prior_info = priors.get(param)
            if isinstance(prior_info, dict) and prior_info.get("low") == prior_info.get(
                "high"
            ):
                continue
            if param not in priors:
                continue
            prior_low = prior_info.get("low", "N/A") if isinstance(prior_info, dict) else "N/A"
            prior_high = prior_info.get("high", "N/A") if isinstance(prior_info, dict) else "N/A"
        else:
            prior_low, prior_high = bounds

        # Format values
        if isinstance(prior_low, (int, float)):
            prior_low_str = f"{prior_low:.4f}"
        else:
            prior_low_str = str(prior_low)

        if isinstance(prior_high, (int, float)):
            prior_high_str = f"{prior_high:.4f}"
        else:
            prior_high_str = str(prior_high)

        # Get median value
        median_val = median_params.get(param, "N/A")
        if isinstance(median_val, (int, float)):
            median_str = f"{median_val:.4f}"
        else:
            median_str = str(median_val)

        # Get sigma value
        sigma_val = rel_sigma_params.get(param, "N/A")
        if isinstance(sigma_val, (int, float)):
            sigma_str = f"{sigma_val:.4f}"
        else:
            sigma_str = str(sigma_val)

        row = (
            f"| {str(param):<{param_width}} | {prior_low_str:<{prior_low_width}} | "
            f"{prior_high_str:<{prior_high_width}} | {median_str:<{median_width}} | "
            f"{sigma_str:<{rel_sigma_width}} |"
        )
        if show_constraints:
            info = constraint_info.get(param)
            if info is None:
                w68_str, dlnL_str, edge_str, label_str = "N/A", "N/A", "-", "N/A"
            else:
                w68_str = f"{info['w68']:.2f}"
                dlnL_str = (
                    f"{info['dlnL']:.2f}" if np.isfinite(info["dlnL"]) else "n/a"
                )
                edge_str = info["edge"]
                label_str = info["label"]
            row += (
                f" {w68_str:<{w68_width}} | {dlnL_str:<{dlnL_width}} | "
                f"{edge_str:<{edge_width}} | {label_str:<{label_width}} |"
            )
        lines.append(row)

    lines.append(border)
    if show_constraints:
        lines.append(format_constraint_details(constraint_info))

    return "\n".join(lines)


if __name__ == "__main__":
    priors_uniform = {
        "loge0": {"low": 53.75, "high": 53.75, "prior_type": "uniform"},
        "logepsb": {"low": -5, "high": -1, "prior_type": "uniform"},
        "logepse": {"low": -1.5, "high": -0.5, "prior_type": "uniform"},
        "logn0": {"low": -2, "high": 0.0, "prior_type": "uniform"},
        "thc": {"low": 0.08, "high": 0.3, "prior_type": "log_uniform"},  # radians
        "thv": {"low": 0.0, "high": 0.1, "prior_type": "log_uniform"},
        "p": {"low": 2.2, "high": 2.2, "prior_type": "uniform"},
        "s": {"low": 4, "high": 4, "prior_type": "uniform"},
        "loglf": {"low": 5, "high": 5, "prior_type": "uniform"},
        "A": {"low": 0.0, "high": 0.0},  ## fix at 0
    }
    median_params = {
        "jetType": "tophat",
        "z": 2.011,
        "logn0": 0,
        "p": 2.07,
        "s": 0,
        "loglf": 3.0,
        "A": 0.0,
        "loge0": 53.70432471174358,
        "logepsb": -2.1332383740487253,
        "logepse": -1.144602182702135,
        "logthc": -1.0245131572950257,
        "logthv": -1.3909562597529446,
    }
    sigma_params = {
        "logn0": 0.1,
        "p": 0.07,
        "s": 0,
        "loglf": 0.0,
        "loge0": 0.070432471174358,
        "logepsb": 0.1332383740487253,
        "logepse": 0.0144602182702135,
        "logthc": 0.00245131572950257,
        "logthv": 0.3909562597529446,
    }

    # Synthetic check of the constraint analyser on a piled flat-profile parameter.
    rng = np.random.default_rng(0)
    n = 5000
    x_epsb = -1.0 - rng.exponential(0.4, n)
    x_epsb = np.clip(x_epsb, -5, -1)
    x_p = rng.normal(2.4, 0.08, n)
    samples = np.column_stack([x_epsb, x_p])
    # Flat profile in epsb, peaked in p.
    lnL = 100.0 - 0.2 * (x_epsb + 1.5) ** 0 - 40.0 * (x_p - 2.4) ** 2
    demo_priors = {
        "logepsb": {"low": -5.0, "high": -1.0},
        "p": {"low": 2.05, "high": 3.0},
    }
    info = analyze_parameter_constraints(
        samples, lnL, ["logepsb", "p"], demo_priors
    )
    print(
        format_parameters_table(
            {"logepsb": float(np.median(x_epsb)), "p": float(np.median(x_p))},
            {"logepsb": 0.2, "p": 0.03},
            demo_priors,
            constraint_info=info,
        )
    )

    table_str = format_parameters_table(median_params, sigma_params, priors_uniform)
    print(table_str)

    params = {
        "jetType": "tophat",
        "z": 2.011,
        "logn0": 0,
        "p": 2.07,
        "s": 0,
        "loglf": 3.0,
        "A": 0.0,
    }
    table_str = format_dict_table(params, "Parameters Dictionary")
    print(table_str)

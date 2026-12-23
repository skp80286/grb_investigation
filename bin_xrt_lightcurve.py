#!/usr/bin/env python3

"""
Bin a Swift-XRT light curve by observing snapshot.

The Burst Analyser already bins each mode to a target signal-to-noise.
This script does the extra combination that is useful for afterglow
fitting, without mixing modes or averaging across Swift snapshots.

Behavior:
    - WT, PC, and optionally WT-slew points stay in separate groups.
    - A new snapshot starts when the mode changes or the gap to the
      previous point exceeds --snapshot-gap.
    - A snapshot longer than --max-dex is split into equal logarithmic pieces.
    - Isolated late-time points stay uncombined.
    - Fluxes are inverse-variance weighted. The bin time is the
      geometric mean of the input times.
    - Combined detections are written as detections, never as upper
      limits.
    - Burst Analyser Density products are converted from 10 keV to
      --energy-kev with the per-bin photon index.
    - ECF-inclusive errors are used when the input provides them.
    - Photon-index uncertainty is added in quadrature by default.

Input, in order of preference:
    --burst-dir   directory of UKSSDC Burst Analyser products
    --grb         looks in data/<GRB>/xrt/burst_analyser
    --input       CSV with Times, Fluxes, FluxErrs, and preferably Mode

The flare end time is burst-specific. Pass it with --tmin when a
catalogue flare should be excluded.

Output columns:
    Times, Filt, Freqs, Fluxes, FluxErrs, UL, Instrument

--extra-columns also writes Mode, Npoints, Tmin, Tmax, and SNR.

Examples:
    python3 bin_xrt_lightcurve.py --grb GRB260924A --tmin 3647 -o xrt_binned.csv
    python3 bin_xrt_lightcurve.py --burst-dir path/to/xrt --incbad --tmin 3647
    python3 bin_xrt_lightcurve.py --input curve.csv --already-converted --tmin 3647
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
FILT_KEV_RE = re.compile(r"([0-9]*\.?[0-9]+)\s*keV", re.IGNORECASE)


H_KEV_S = 4.135667696e-18
E_DENSITY_KEV = 10.0
JY_TO_MJY = 1000.0
FIT_COLUMNS = [
    "Times",
    "Filt",
    "Freqs",
    "Fluxes",
    "FluxErrs",
    "UL",
    "Instrument",
]
EXTRA_COLUMNS = ["Mode", "Npoints", "Tmin", "Tmax", "SNR"]

BURST_COLUMNS = [
    "Time",
    "TimePos",
    "TimeNeg",
    "Flux",
    "FluxPos",
    "FluxNeg",
    "FluxPosWithECFErr",
    "FluxNegWithECFErr",
    "Gamma",
    "GammaPos",
    "GammaNeg",
    "ECF",
    "ECFPos",
    "ECFNeg",
]

UL_TRUE = {"Y", "YES", "1", "TRUE"}


def frequency_hz(energy_kev):
    return float(energy_kev) / H_KEV_S


def filter_name(energy_kev):
    if np.isclose(energy_kev, 1.0):
        return "X-ray(1keV)"
    if np.isclose(energy_kev, 10.0):
        return "X-ray(10keV)"
    text = f"{energy_kev:g}"
    return f"X-ray({text}keV)"


def grb_dirname(name):
    return str(name).replace(" ", "").replace("/", "")


def _is_upper_limit(value):
    if pd.isna(value):
        return False
    return str(value).strip().upper() in UL_TRUE


def _max_abs_err(plus, minus):
    plus = np.abs(np.asarray(plus, dtype=float))
    minus = np.abs(np.asarray(minus, dtype=float))
    return np.maximum(plus, minus)


def weighted_bin(times, fluxes, errors, systematic=0.0):
    """Inverse-variance weighted mean at the geometric-mean time."""

    times = np.asarray(times, dtype=float)
    fluxes = np.asarray(fluxes, dtype=float)
    errors = np.asarray(errors, dtype=float)

    valid = (
        np.isfinite(times)
        & np.isfinite(fluxes)
        & np.isfinite(errors)
        & (times > 0)
        & (errors > 0)
        & (fluxes > 0)
    )
    times = times[valid]
    fluxes = fluxes[valid]
    errors = errors[valid]
    if len(times) == 0:
        return None

    weights = 1.0 / errors**2
    flux = np.sum(weights * fluxes) / np.sum(weights)
    stat_error = np.sqrt(1.0 / np.sum(weights))
    sys_error = systematic * abs(flux)
    total_error = np.sqrt(stat_error**2 + sys_error**2)
    time = np.exp(np.mean(np.log(times)))
    return time, flux, total_error, len(times), float(np.min(times)), float(np.max(times))


def convert_density_to_energy(
    flux_10,
    err_10,
    gamma,
    gamma_err,
    energy_kev,
    propagate_gamma=True,
):
    """
    Convert unabsorbed 10 keV flux density to another energy.

    F_nu(E) = F_nu(10 keV) * (10 / E)^(Gamma - 1)
    """

    flux_10 = np.asarray(flux_10, dtype=float)
    err_10 = np.asarray(err_10, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    ratio = E_DENSITY_KEV / float(energy_kev)
    scale = ratio ** (gamma - 1.0)
    flux = flux_10 * scale
    frac_flux = np.divide(err_10, flux_10, out=np.full_like(err_10, np.nan), where=flux_10 > 0)
    variance = frac_flux**2
    if propagate_gamma and not np.isclose(energy_kev, E_DENSITY_KEV):
        gamma_err = np.asarray(gamma_err, dtype=float)
        variance = variance + (np.log(ratio) * gamma_err) ** 2
    err = np.abs(flux) * np.sqrt(variance)
    return flux, err, scale


def _mode_from_name(name):
    upper = name.upper()
    if "WTSLEW" in upper or "SLEW" in upper:
        return "WTSLEW"
    if re.search(r"(^|[^A-Z])WT([^A-Z]|$)", upper) or "WT_" in upper or "_WT" in upper:
        return "WT"
    if re.search(r"(^|[^A-Z])PC([^A-Z]|$)", upper) or "PC_" in upper or "_PC" in upper:
        return "PC"
    if "WT" in upper:
        return "WT"
    if "PC" in upper:
        return "PC"
    return "XRT"


def filt_energy_kev(filt_values):
    energies = []
    for value in pd.Series(filt_values).astype(str):
        match = FILT_KEV_RE.search(value)
        energies.append(float(match.group(1)) if match else np.nan)
    return np.asarray(energies, dtype=float)


def _read_burst_dat(path, mode, error_type):
    df = pd.read_csv(path, header=None, names=BURST_COLUMNS)
    if error_type == "ecf":
        err = _max_abs_err(df["FluxPosWithECFErr"], df["FluxNegWithECFErr"])
    else:
        err = _max_abs_err(df["FluxPos"], df["FluxNeg"])
    gamma_err = _max_abs_err(df["GammaPos"], df["GammaNeg"])
    time_err = _max_abs_err(df["TimePos"], df["TimeNeg"])
    out = pd.DataFrame(
        {
            "Times": df["Time"].astype(float),
            "TimeErr": time_err,
            "Flux10_mJy": df["Flux"].astype(float) * JY_TO_MJY,
            "FluxErr10_mJy": err * JY_TO_MJY,
            "Gamma": df["Gamma"].astype(float),
            "GammaErr": gamma_err,
            "Mode": mode,
            "UL": np.where(df["Flux"].astype(float) > 0, "N", "Y"),
        }
    )
    return out


def _parse_qdp_table(path):
    rows = []
    with open(path) as handle:
        for line in handle:
            text = line.strip()
            if not text or text.startswith("!") or text.startswith("READ") or text.startswith("NO"):
                continue
            parts = text.split()
            if len(parts) < 6:
                continue
            try:
                rows.append(
                    {
                        "Times": float(parts[0]),
                        "TimePos": float(parts[1]),
                        "TimeNeg": float(parts[2]),
                        "Value": float(parts[3]),
                        "ErrPos": float(parts[4]),
                        "ErrNeg": float(parts[5]),
                    }
                )
            except ValueError:
                continue
    if not rows:
        raise ValueError(f"no data rows in {path}")
    return pd.DataFrame(rows)


def _read_burst_qdp(flux_path, gamma_path, mode):
    flux = _parse_qdp_table(flux_path)
    gamma = _parse_qdp_table(gamma_path)
    merged = flux.merge(gamma, on="Times", suffixes=("_flux", "_gamma"))
    if merged.empty:
        raise ValueError(f"no overlapping times between {flux_path} and {gamma_path}")
    time_err = _max_abs_err(merged["TimePos_flux"], merged["TimeNeg_flux"])
    flux_err = _max_abs_err(merged["ErrPos_flux"], merged["ErrNeg_flux"])
    gamma_err = _max_abs_err(merged["ErrPos_gamma"], merged["ErrNeg_gamma"])
    return pd.DataFrame(
        {
            "Times": merged["Times"].astype(float),
            "TimeErr": time_err,
            "Flux10_mJy": merged["Value_flux"].astype(float) * JY_TO_MJY,
            "FluxErr10_mJy": flux_err * JY_TO_MJY,
            "Gamma": merged["Value_gamma"].astype(float),
            "GammaErr": gamma_err,
            "Mode": mode,
            "UL": np.where(merged["Value_flux"].astype(float) > 0, "N", "Y"),
        }
    )


def _find_dat_files(burst_dir, incbad=False, warn=True):
    variants = {}
    for path in sorted(Path(burst_dir).glob("*")):
        if not path.is_file():
            continue
        name = path.name
        if "Density" not in name and "DENSITY" not in name:
            continue
        if path.suffix.lower() not in {".dat", ".txt", ".csv"}:
            continue
        mode = _mode_from_name(name)
        is_incbad = "incbad" in name.lower()
        variants.setdefault(mode, {})[is_incbad] = path

    found = {}
    used_fallback = False
    for mode, files in variants.items():
        if incbad and True in files:
            found[mode] = files[True]
        elif False in files:
            found[mode] = files[False]
            if incbad:
                used_fallback = True
        elif True in files:
            found[mode] = files[True]
            if not incbad:
                used_fallback = True
    if warn and incbad and used_fallback:
        print(
            "warning: --incbad was set, but some modes have only the default "
            "Density files; using those files",
            file=sys.stderr,
        )
    elif warn and (not incbad) and used_fallback:
        print(
            "warning: only incbad Density files were found; using those files",
            file=sys.stderr,
        )
    return found


def _qdp_flux_gamma_pairs(burst_dir, incbad, warn=True):
    burst_dir = Path(burst_dir)
    pairs = []
    specs = [
        ("WTSLEW", "xrt_flux_wtslew_DENSITY.qdp", "xrt_gamma_wtslew.qdp"),
        ("WT", "xrt_flux_wt_DENSITY.qdp", "xrt_gamma_wt.qdp"),
    ]
    pc_default = ("PC", "xrt_flux_pc_DENSITY.qdp", "xrt_gamma_pc.qdp")
    pc_incbad = ("PC", "xrt_flux_pc_DENSITY_incbad.qdp", "xrt_gamma_pc_incbad.qdp")
    if incbad:
        specs.extend([pc_incbad, pc_default])
    else:
        specs.extend([pc_default, pc_incbad])

    seen_modes = set()
    for mode, flux_name, gamma_name in specs:
        if mode in seen_modes:
            continue
        flux_path = burst_dir / flux_name
        gamma_path = burst_dir / gamma_name
        if flux_path.exists() and gamma_path.exists():
            pairs.append((mode, flux_path, gamma_path))
            seen_modes.add(mode)
            if warn and mode == "PC" and incbad and "incbad" not in flux_name:
                print(
                    "warning: --incbad was set, but PC incbad QDP files were "
                    "not found; using the default PC products",
                    file=sys.stderr,
                )
            if warn and mode == "PC" and (not incbad) and "incbad" in flux_name:
                print(
                    "warning: only PC incbad QDP files were found; using those files",
                    file=sys.stderr,
                )
    return pairs


def load_burst_analyser(burst_dir, error_type="ecf", incbad=False, include_slew=False):
    burst_dir = Path(burst_dir)
    if not burst_dir.is_dir():
        raise FileNotFoundError(f"burst-analyser directory not found: {burst_dir}")

    frames = []
    dat_files = _find_dat_files(burst_dir, incbad=incbad)
    if dat_files:
        if error_type == "ecf":
            source = "Burst Analyser .dat files with ECF errors"
        else:
            source = "Burst Analyser .dat files with statistical errors"
        if any("incbad" in path.name.lower() for path in dat_files.values()):
            source += " (incbad)"
        for mode, path in dat_files.items():
            if mode == "WTSLEW" and not include_slew:
                continue
            frames.append(_read_burst_dat(path, mode, error_type))
    else:
        pairs = _qdp_flux_gamma_pairs(burst_dir, incbad=incbad)
        if not pairs:
            raise FileNotFoundError(
                f"no XRT Density products in {burst_dir}. "
                "Expected XRT_Density_WT.dat / XRT_Density_PC.dat or "
                "xrt_flux_*_DENSITY*.qdp with matching gamma files."
            )
        source = (
            "Burst Analyser QDP files with statistical errors"
            + (" (PC incbad)" if incbad else "")
        )
        if error_type == "ecf":
            print(
                "warning: QDP Density files do not carry ECF errors; "
                "using statistical errors",
                file=sys.stderr,
            )
        for mode, flux_path, gamma_path in pairs:
            if mode == "WTSLEW" and not include_slew:
                continue
            frames.append(_read_burst_qdp(flux_path, gamma_path, mode))

    if not frames:
        raise RuntimeError(f"no XRT density rows loaded from {burst_dir}")

    data = pd.concat(frames, ignore_index=True)
    data.sort_values(["Times", "Mode"], inplace=True)
    data.reset_index(drop=True, inplace=True)
    return data, source


def load_csv(path, mode_column=None):
    df = pd.read_csv(path)
    required = ["Times", "Fluxes", "FluxErrs"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(missing)}")

    if "Filt" in df.columns:
        xray = df["Filt"].astype(str).str.contains("X-ray|XRT|keV", case=False, regex=True)
        if xray.any():
            df = df.loc[xray].copy()

    mode = None
    candidates = []
    if mode_column:
        candidates.append(mode_column)
    candidates.extend(["Mode", "mode", "ObsMode", "obs_mode"])
    for column in candidates:
        if column in df.columns:
            mode = df[column].astype(str).str.strip().str.upper()
            break
    if mode is None:
        mode = pd.Series(["XRT"] * len(df), index=df.index)
        print(
            "warning: no Mode column in the CSV; WT and PC cannot be separated",
            file=sys.stderr,
        )

    gamma = df["Gamma"].astype(float) if "Gamma" in df.columns else np.full(len(df), np.nan)
    if "GammaErr" in df.columns:
        gamma_err = df["GammaErr"].astype(float)
    elif "GammaPos" in df.columns and "GammaNeg" in df.columns:
        gamma_err = _max_abs_err(df["GammaPos"], df["GammaNeg"])
    else:
        gamma_err = np.zeros(len(df))

    time_err = df["TimeErr"].astype(float) if "TimeErr" in df.columns else np.zeros(len(df))
    ul = df["UL"] if "UL" in df.columns else pd.Series(["N"] * len(df), index=df.index)

    out = pd.DataFrame(
        {
            "Times": pd.to_numeric(df["Times"], errors="coerce"),
            "TimeErr": time_err,
            "Fluxes": pd.to_numeric(df["Fluxes"], errors="coerce"),
            "FluxErrs": pd.to_numeric(df["FluxErrs"], errors="coerce"),
            "Gamma": gamma,
            "GammaErr": gamma_err,
            "Mode": mode.to_numpy(),
            "UL": ul.to_numpy(),
            "Filt": df["Filt"].astype(str) if "Filt" in df.columns else "",
            "Freqs": pd.to_numeric(df["Freqs"], errors="coerce") if "Freqs" in df.columns else np.nan,
        }
    )
    return out


def burst_dir_has_products(path):
    path = Path(path)
    if not path.is_dir():
        return False
    if _find_dat_files(path, incbad=False, warn=False) or _find_dat_files(
        path, incbad=True, warn=False
    ):
        return True
    if _qdp_flux_gamma_pairs(path, incbad=False, warn=False) or _qdp_flux_gamma_pairs(
        path, incbad=True, warn=False
    ):
        return True
    return False


def resolve_burst_dir(grb=None, burst_dir=None, root=None):
    if burst_dir is not None:
        return Path(burst_dir)
    if grb is None:
        return None
    root = Path(root) if root is not None else SCRIPT_DIR
    dirname = grb_dirname(grb)
    candidates = [
        root / "data" / dirname / "xrt" / "burst_analyser",
        root / "data" / dirname / "xrt",
        root / "data" / dirname / "burst_analyser",
        root / dirname / "xrt" / "burst_analyser",
        root / dirname / "xrt",
    ]
    for path in candidates:
        if burst_dir_has_products(path):
            return path
    raise FileNotFoundError(
        "could not find Burst Analyser products for "
        f"{grb}. Tried: " + ", ".join(str(path) for path in candidates)
    )


def csv_conversion_plan(raw, energy_kev, already_converted):
    """Decide whether CSV fluxes still need the 10 keV Density conversion."""

    if already_converted:
        return False, float(energy_kev)

    energies = filt_energy_kev(raw["Filt"])
    known = energies[np.isfinite(energies)]
    if len(known):
        unique = np.unique(np.round(known, decimals=6))
        if len(unique) > 1:
            raise ValueError(
                "CSV contains more than one X-ray energy; "
                "split or convert the file before binning"
            )
        source_energy = float(unique[0])
        if np.isclose(source_energy, energy_kev):
            return False, source_energy
        if not np.isclose(source_energy, E_DENSITY_KEV):
            raise ValueError(
                f"CSV is at {source_energy:g} keV; this script converts from "
                "10 keV Density. Pass --already-converted if the fluxes are "
                "already at --energy-kev"
            )
        if not raw["Gamma"].notna().all():
            raise ValueError(
                "CSV is at 10 keV and --energy-kev is not 10; "
                "add a Gamma column or pass --already-converted"
            )
        if np.allclose(raw["GammaErr"].fillna(0.0), 0.0):
            print(
                "warning: CSV has no GammaErr; photon-index uncertainty "
                "will be omitted from the converted errors",
                file=sys.stderr,
            )
        return True, E_DENSITY_KEV

    if np.isclose(energy_kev, E_DENSITY_KEV):
        return False, E_DENSITY_KEV
    if raw["Gamma"].notna().all():
        print(
            "warning: CSV has no keV label in Filt; treating fluxes as "
            "10 keV Density",
            file=sys.stderr,
        )
        if np.allclose(raw["GammaErr"].fillna(0.0), 0.0):
            print(
                "warning: CSV has no GammaErr; photon-index uncertainty "
                "will be omitted from the converted errors",
                file=sys.stderr,
            )
        return True, E_DENSITY_KEV
    raise ValueError(
        "CSV energy is unknown. Label Filt as X-ray(10keV) or X-ray(1keV), "
        "or pass --already-converted"
    )


def prepare_points(
    raw,
    energy_kev,
    source_energy_kev,
    propagate_gamma,
    convert,
):
    data = raw.copy()
    if convert:
        if data["Gamma"].isna().any():
            raise ValueError("photon index Gamma is required to change energy")
        flux, err, _ = convert_density_to_energy(
            data["Flux10_mJy"] if "Flux10_mJy" in data.columns else data["Fluxes"],
            data["FluxErr10_mJy"] if "FluxErr10_mJy" in data.columns else data["FluxErrs"],
            data["Gamma"],
            data["GammaErr"],
            energy_kev,
            propagate_gamma=propagate_gamma,
        )
        data["Fluxes"] = flux
        data["FluxErrs"] = err
    elif "Fluxes" not in data.columns:
        if np.isclose(energy_kev, source_energy_kev):
            data["Fluxes"] = data["Flux10_mJy"]
            data["FluxErrs"] = data["FluxErr10_mJy"]
        else:
            raise ValueError("CSV input needs Fluxes and FluxErrs")

    data["Filt"] = filter_name(energy_kev)
    data["Freqs"] = frequency_hz(energy_kev)
    data["Instrument"] = "Swift-XRT"
    return data


def apply_time_cuts(data, tmin=None, tmax=None, time_offset=0.0):
    out = data.copy()
    if tmin is not None:
        out = out.loc[out["Times"] >= float(tmin)]
    if tmax is not None:
        out = out.loc[out["Times"] <= float(tmax)]
    if time_offset:
        out["Times"] = out["Times"] + float(time_offset)
    return out.reset_index(drop=True)


def snapshot_groups(data, snapshot_gap):
    """Split into snapshots. Mode changes and large gaps both start a group."""

    if data.empty:
        return []

    ordered = data.sort_values(["Times", "Mode"]).reset_index(drop=True)
    groups = []
    start = 0
    for i in range(1, len(ordered)):
        gap = ordered.loc[i, "Times"] - ordered.loc[i - 1, "Times"]
        mode_change = ordered.loc[i, "Mode"] != ordered.loc[i - 1, "Mode"]
        if mode_change or gap > snapshot_gap:
            groups.append(ordered.iloc[start:i].copy())
            start = i
    groups.append(ordered.iloc[start:].copy())
    return groups


def split_long_snapshot(snapshot, max_dex):
    if len(snapshot) <= 1 or max_dex is None or max_dex <= 0:
        return [snapshot]

    tmin = float(snapshot["Times"].min())
    tmax = float(snapshot["Times"].max())
    if tmin <= 0 or tmax <= tmin:
        return [snapshot]
    dex = np.log10(tmax / tmin)
    if dex <= max_dex:
        return [snapshot]

    n_parts = int(np.ceil(dex / max_dex - 1.0e-12))
    n_parts = max(n_parts, 2)
    edges = np.linspace(np.log10(tmin), np.log10(tmax), n_parts + 1)
    bounds = 10.0**edges
    bounds[0] = min(bounds[0], tmin)
    bounds[-1] = max(bounds[-1], tmax)

    pieces = []
    for i in range(len(bounds) - 1):
        left = bounds[i]
        right = bounds[i + 1]
        if i == len(bounds) - 2:
            mask = (snapshot["Times"] >= left) & (snapshot["Times"] <= right)
        else:
            mask = (snapshot["Times"] >= left) & (snapshot["Times"] < right)
        chunk = snapshot.loc[mask]
        if len(chunk):
            pieces.append(chunk.copy())
    return pieces or [snapshot]


def bin_xrt(
    data,
    snapshot_gap=2000.0,
    max_dex=0.05,
    systematic=0.0,
    drop_upper_limits=True,
    long_bin_frac=None,
    drop_long_bins=False,
):
    work = data.copy()
    work = work.loc[
        np.isfinite(work["Times"])
        & np.isfinite(work["Fluxes"])
        & np.isfinite(work["FluxErrs"])
        & (work["Times"] > 0)
        & (work["FluxErrs"] > 0)
    ].copy()

    ul_mask = work["UL"].map(_is_upper_limit) | (work["Fluxes"] <= 0)
    upper_limits = work.loc[ul_mask].copy()
    work = work.loc[~ul_mask].copy()

    if long_bin_frac is not None and long_bin_frac > 0 and "TimeErr" in work.columns:
        long_mask = work["TimeErr"] > (long_bin_frac * work["Times"])
        n_long = int(long_mask.sum())
        if n_long:
            print(
                f"warning: {n_long} input bins have time half-width > "
                f"{long_bin_frac:g} of the bin centre",
                file=sys.stderr,
            )
            if drop_long_bins:
                work = work.loc[~long_mask].copy()

    rows = []
    for snapshot in snapshot_groups(work, snapshot_gap):
        for chunk in split_long_snapshot(snapshot, max_dex):
            result = weighted_bin(
                chunk["Times"],
                chunk["Fluxes"],
                chunk["FluxErrs"],
                systematic=systematic,
            )
            if result is None:
                continue
            time, flux, error, npoints, tmin, tmax = result
            modes = list(dict.fromkeys(chunk["Mode"].astype(str)))
            mode = modes[0] if len(modes) == 1 else "Multiple"
            rows.append(
                {
                    "Times": time,
                    "Filt": chunk["Filt"].iloc[0],
                    "Freqs": float(chunk["Freqs"].iloc[0]),
                    "Fluxes": flux,
                    "FluxErrs": error,
                    "UL": "N",
                    "Instrument": "Swift-XRT",
                    "Mode": mode,
                    "Npoints": npoints,
                    "Tmin": tmin,
                    "Tmax": tmax,
                    "SNR": flux / error if error > 0 else np.nan,
                }
            )

    if not drop_upper_limits:
        for _, row in upper_limits.iterrows():
            flux = float(row["Fluxes"]) if np.isfinite(row["Fluxes"]) else np.nan
            error = float(row["FluxErrs"]) if np.isfinite(row["FluxErrs"]) else np.nan
            rows.append(
                {
                    "Times": float(row["Times"]),
                    "Filt": row["Filt"],
                    "Freqs": float(row["Freqs"]),
                    "Fluxes": flux,
                    "FluxErrs": error,
                    "UL": "Y",
                    "Instrument": "Swift-XRT",
                    "Mode": str(row["Mode"]),
                    "Npoints": 1,
                    "Tmin": float(row["Times"]),
                    "Tmax": float(row["Times"]),
                    "SNR": flux / error if error and error > 0 and np.isfinite(flux) else np.nan,
                }
            )

    if not rows:
        return pd.DataFrame(columns=FIT_COLUMNS + EXTRA_COLUMNS)

    output = pd.DataFrame(rows)
    output.sort_values(["Times", "Mode"], inplace=True)
    output.reset_index(drop=True, inplace=True)
    return output


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Bin a Swift-XRT light curve by observing snapshot. "
            "WT and PC stay separate, and bins do not cross large time gaps."
        ),
        epilog=(
            "Examples:\n"
            "  python3 bin_xrt_lightcurve.py --grb GRB260924A --tmin 3647 -o xrt_binned.csv\n"
            "  python3 bin_xrt_lightcurve.py --burst-dir path/to/xrt --incbad --extra-columns\n"
            "  python3 bin_xrt_lightcurve.py --input curve_1keV.csv --already-converted"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--grb", help="GRB name, for example GRB 260924A or GRB260924A")
    source.add_argument("--burst-dir", help="Directory of Burst Analyser XRT products")
    source.add_argument("--input", help="CSV light curve with Times, Fluxes, FluxErrs")

    parser.add_argument("-o", "--output", default=None, help="Output CSV (default: stdout)")
    parser.add_argument(
        "--root",
        default=None,
        help="Project root used with --grb (default: directory of this script)",
    )
    parser.add_argument(
        "--energy-kev",
        type=float,
        default=1.0,
        help="Output energy in keV (default: 1)",
    )
    parser.add_argument(
        "--error-type",
        choices=("ecf", "stat"),
        default="ecf",
        help="Burst Analyser error column (default: ecf)",
    )
    parser.add_argument(
        "--propagate-gamma",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Add photon-index uncertainty in quadrature (default: true)",
    )
    parser.add_argument(
        "--incbad",
        action="store_true",
        help="Use PC products that include bad-centroid bins",
    )
    parser.add_argument(
        "--include-slew",
        action="store_true",
        help="Keep WT slew points",
    )
    parser.add_argument(
        "--snapshot-gap",
        type=float,
        default=2000.0,
        help="Gap in seconds that starts a new snapshot (default: 2000)",
    )
    parser.add_argument(
        "--max-dex",
        type=float,
        default=0.05,
        help="Split a snapshot longer than this many dex (default: 0.05)",
    )
    parser.add_argument(
        "--systematic",
        type=float,
        default=0.0,
        help="Fractional systematic error added in quadrature (default: 0)",
    )
    parser.add_argument(
        "--tmin",
        type=float,
        default=None,
        help="Drop points before this time, in the input clock",
    )
    parser.add_argument(
        "--tmax",
        type=float,
        default=None,
        help="Drop points after this time, in the input clock",
    )
    parser.add_argument(
        "--time-offset",
        type=float,
        default=0.0,
        help="Seconds added to every time after the --tmin/--tmax cuts",
    )
    parser.add_argument(
        "--mode-column",
        default=None,
        help="CSV column that stores WT/PC mode",
    )
    parser.add_argument(
        "--keep-upper-limits",
        action="store_true",
        help="Keep non-positive input fluxes as upper limits instead of dropping them",
    )
    parser.add_argument(
        "--long-bin-frac",
        type=float,
        default=0.05,
        help="Warn when a bin time error exceeds this fraction of the centre (default: 0.05)",
    )
    parser.add_argument(
        "--drop-long-bins",
        action="store_true",
        help="Drop bins flagged by --long-bin-frac",
    )
    parser.add_argument(
        "--extra-columns",
        action="store_true",
        help="Write Mode, Npoints, Tmin, Tmax, and SNR",
    )
    parser.add_argument(
        "--already-converted",
        action="store_true",
        help="CSV fluxes are already at --energy-kev; do not convert from 10 keV",
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.energy_kev <= 0:
        raise SystemExit("error: --energy-kev must be positive")
    if args.snapshot_gap <= 0:
        raise SystemExit("error: --snapshot-gap must be positive")
    if args.max_dex is not None and args.max_dex < 0:
        raise SystemExit("error: --max-dex must be >= 0")

    convert = False
    source_energy = args.energy_kev
    if args.input:
        raw = load_csv(args.input, mode_column=args.mode_column)
        source = f"CSV {args.input}"
        convert, source_energy = csv_conversion_plan(
            raw,
            energy_kev=args.energy_kev,
            already_converted=args.already_converted,
        )
        if convert:
            raw["Flux10_mJy"] = raw["Fluxes"]
            raw["FluxErr10_mJy"] = raw["FluxErrs"]
    else:
        burst_dir = resolve_burst_dir(grb=args.grb, burst_dir=args.burst_dir, root=args.root)
        raw, source = load_burst_analyser(
            burst_dir,
            error_type=args.error_type,
            incbad=args.incbad,
            include_slew=args.include_slew,
        )
        convert = True
        source_energy = E_DENSITY_KEV

    points = prepare_points(
        raw,
        energy_kev=args.energy_kev,
        source_energy_kev=source_energy,
        propagate_gamma=args.propagate_gamma,
        convert=convert,
    )
    points = apply_time_cuts(
        points,
        tmin=args.tmin,
        tmax=args.tmax,
        time_offset=args.time_offset,
    )
    binned = bin_xrt(
        points,
        snapshot_gap=args.snapshot_gap,
        max_dex=args.max_dex,
        systematic=args.systematic,
        drop_upper_limits=not args.keep_upper_limits,
        long_bin_frac=args.long_bin_frac,
        drop_long_bins=args.drop_long_bins,
    )

    columns = FIT_COLUMNS + EXTRA_COLUMNS if args.extra_columns else FIT_COLUMNS
    output = binned.loc[:, columns]

    print(f"source:         {source}", file=sys.stderr)
    print(f"input points:   {len(points)}", file=sys.stderr)
    print(f"output points:  {len(output)}", file=sys.stderr)
    print(f"energy:         {args.energy_kev:g} keV", file=sys.stderr)
    print(f"snapshot gap:   {args.snapshot_gap:g} s", file=sys.stderr)
    print(f"max dex:        {args.max_dex:g}", file=sys.stderr)
    if len(binned):
        modes = ", ".join(
            f"{mode}={count}"
            for mode, count in binned["Mode"].value_counts(sort=False).items()
        )
        print(f"modes:          {modes}", file=sys.stderr)

    if args.output:
        output.to_csv(args.output, index=False)
        print(f"written to:     {args.output}", file=sys.stderr)
    else:
        output.to_csv(sys.stdout, index=False)
        sys.stdout.flush()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        raise SystemExit(f"error: {exc}") from None

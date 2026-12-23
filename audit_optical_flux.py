#!/usr/bin/env python3
"""Reconstruct optical/NIR photometry for a GRB and compare it with fitting CSVs.

The script is GRB-agnostic. Burst-specific inputs live in a YAML config:

    python3 audit_optical_flux.py --grb GRB260924A
    python3 audit_optical_flux.py --config data/GRB260924A/optical_audit.yaml

Required config keys: grb, t0, redshift, ebv_sf11, photometry.
Each photometry row needs times_gcn, filt, mag, system, ul, instrument.
Optional files (fitting_csv, full_corr_csv, photometry_csv, ...) are read from
data/<grb>/ when present.
"""

from __future__ import annotations

import argparse
import io
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import astropy.units as u
from astropy.time import Time
from dust_extinction.parameter_averages import F99
from eazy.igm import Inoue14

ROOT = Path(__file__).resolve().parent
FILTER_DIR = ROOT / "work" / "filters"
FILTER_DIR.mkdir(parents=True, exist_ok=True)

C_A_S = 2.99792458e18  # Angstrom/s

# Vega -> AB offsets. UVOT: Breeveld et al. 2011. J/R/I: Blanton & Roweis 2007.
VEGA_TO_AB = {
    "white": 0.80,
    "u": 1.02,
    "b": -0.13,
    "v": -0.01,
    "w1": 1.51,
    "m2": 1.69,
    "w2": 1.73,
    "U": 0.79,
    "B": -0.09,
    "V": 0.02,
    "R": 0.21,
    "I": 0.45,
    "J": 0.91,
    "H": 1.39,
    "K": 1.85,
    "Ks": 1.85,
}

PIVOT_AA = {
    "white": 3472.0,
    "u": 3465.0,
    "b": 4392.0,
    "v": 5468.0,
    "w1": 2600.0,
    "m2": 2246.0,
    "w2": 1928.0,
    "U": 3656.0,
    "B": 4353.0,
    "V": 5477.0,
    "g": 4770.0,
    "r": 6231.0,
    "i": 7625.0,
    "z": 9134.0,
    "R": 6580.0,
    "I": 8060.0,
    "J": 12350.0,
    "H": 16620.0,
    "Hs": 15500.0,
    "K": 21900.0,
    "Ks": 21590.0,
}

FREQ_HZ = {
    "white": 8.64e14,
    "u": 8.56e14,
    "b": 6.93e14,
    "v": 5.55e14,
    "w1": 1.14e15,
    "m2": 1.34e15,
    "w2": 1.48e15,
    "U": 8.20e14,
    "B": 6.89e14,
    "V": 5.47e14,
    "g": 6.40e14,
    "r": 4.86e14,
    "i": 3.93e14,
    "z": 3.36e14,
    "R": 4.677e14,
    "I": 3.72e14,
    "J": 2.398e14,
    "H": 1.831e14,
    "Hs": 1.928e14,
    "K": 1.37e14,
    "Ks": 1.396e14,
}

SVO_IDS = {
    "white": "Swift/UVOT.white",
    "u": "Swift/UVOT.U",
    "b": "Swift/UVOT.B",
    "v": "Swift/UVOT.V",
    "w1": "Swift/UVOT.UVW1",
    "m2": "Swift/UVOT.UVM2",
    "w2": "Swift/UVOT.UVW2",
    "U": "Generic/Johnson.U",
    "B": "Generic/Johnson.B",
    "V": "Generic/Johnson.V",
    "g": "SLOAN/SDSS.g",
    "r": "SLOAN/SDSS.r",
    "i": "SLOAN/SDSS.i",
    "z": "SLOAN/SDSS.z",
    "R": "Generic/Cousins.R",
    "I": "Generic/Cousins.I",
    "J": "2MASS/2MASS.J",
    "H": "2MASS/2MASS.H",
    "Hs": "2MASS/2MASS.H",
    "K": "2MASS/2MASS.Ks",
    "Ks": "2MASS/2MASS.Ks",
}

RED_BANDS_DEFAULT_AIGM0 = {
    "r", "i", "z", "R", "I", "J", "H", "Hs", "K", "Ks", "V",
}


def ab_to_mjy(mag):
    return 3.631e6 * 10.0 ** (-0.4 * np.asarray(mag, dtype=float))


def magerr_to_fluxerr(flux, magerr):
    return np.asarray(flux) * (0.4 * np.log(10.0)) * np.asarray(magerr)


def download_filter(band):
    svo_id = SVO_IDS[band]
    path = FILTER_DIR / (svo_id.replace("/", "_") + ".txt")
    legacy = ROOT / "work" / "GRB260924A" / "filters" / path.name
    if (not path.exists() or path.stat().st_size == 0) and legacy.exists():
        path.write_text(legacy.read_text())
    if path.exists() and path.stat().st_size > 0:
        data = np.loadtxt(path)
        return data[:, 0], data[:, 1]
    url = f"https://svo2.cab.inta-csic.es/theory/fps/getdata.php?format=ascii&id={svo_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        text = resp.read().decode("ascii", errors="replace")
    path.write_text(text)
    data = np.loadtxt(io.StringIO(text))
    return data[:, 0], data[:, 1]


def load_filters(bands):
    curves = {}
    for band in bands:
        if band not in SVO_IDS:
            print(f"WARNING: no SVO filter ID for band {band}")
            curves[band] = None
            continue
        try:
            curves[band] = download_filter(band)
        except Exception as exc:
            print(f"WARNING: could not load filter {band}: {exc}")
            curves[band] = None
    return curves


def galactic_alambda_f99(band, ebv_sf11, rv):
    if band not in PIVOT_AA:
        return np.nan
    ext = F99(Rv=rv)
    return float(ext(PIVOT_AA[band] * u.AA) * rv * ebv_sf11)


def igm_transmission_pivot(igm, band, redshift):
    if band not in PIVOT_AA:
        return np.nan
    lam = np.array([PIVOT_AA[band]], dtype=float)
    return float(np.asarray(igm.full_IGM(redshift, lam)).reshape(-1)[0])


def igm_transmission_filter(igm, band, curves, redshift):
    curve = curves.get(band)
    if curve is None:
        return np.nan
    wave, resp = curve
    ok = resp > 0
    wave, resp = wave[ok], resp[ok]
    if wave.size < 3:
        return np.nan
    trans = np.asarray(igm.full_IGM(redshift, wave.astype(float)), dtype=float)
    weight = resp / wave
    return float(np.trapz(trans * weight, wave) / np.trapz(weight, wave))


def t_to_a(trans):
    trans = np.asarray(trans, dtype=float)
    out = np.full_like(trans, np.nan, dtype=float)
    good = trans > 0
    out[good] = -2.5 * np.log10(trans[good])
    out[~good] = np.inf
    return out


def load_config(path):
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config {path} is not a mapping")
    for key in ("grb", "t0", "redshift", "ebv_sf11", "photometry"):
        if key not in cfg:
            raise KeyError(f"Config {path} is missing required key '{key}'")
    return cfg


def resolve_config_path(args):
    if args.config:
        return Path(args.config).expanduser().resolve()
    if not args.grb:
        raise SystemExit("Specify --grb NAME or --config PATH")
    path = ROOT / "data" / args.grb / "optical_audit.yaml"
    if not path.exists():
        raise SystemExit(f"No config found at {path}")
    return path


def source_table(cfg):
    rows = []
    for raw in cfg["photometry"]:
        row = dict(raw)
        row.setdefault("mjd", np.nan)
        row.setdefault("mag_err", np.nan)
        row.setdefault("gcn", "")
        row.setdefault("notes", "")
        row.setdefault("fit_match", True)
        row.setdefault("omit_reason", "")
        if row["mjd"] is None:
            row["mjd"] = np.nan
        if row["mag_err"] is None:
            row["mag_err"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def load_fit_optical(path):
    df = pd.read_csv(path)
    optical = df[~df["Filt"].astype(str).str.contains("radio|X-ray|LAT", case=False, regex=True)].copy()
    return optical


def match_fit(row, fit_df, time_tol=30.0):
    if fit_df is None or len(fit_df) == 0:
        return None
    if not bool(row.get("fit_match", True)):
        return None
    filt = str(row["filt"])
    cand = fit_df[fit_df["Filt"].astype(str).str.replace("-IR", "", regex=False) == filt]
    if cand.empty:
        alt = {"R": "r", "Hs": "H", "K": "Ks"}.get(filt)
        if alt is not None:
            cand = fit_df[fit_df["Filt"] == alt]
    if cand.empty:
        return None
    dt = np.abs(cand["Times"].astype(float) - float(row["times_fit"]))
    dt = np.minimum(dt, np.abs(cand["Times"].astype(float) - float(row["times_gcn"])))
    j = dt.idxmin()
    if dt.loc[j] > time_tol:
        return None
    return cand.loc[j]


def nearest_phot(df, row, mag_col, flux_col=None, time_tol=120.0):
    if df is None or df.empty:
        return np.nan, np.nan
    inst = df["Instrument"].astype(str).str.strip()
    filt = df["Filt"].astype(str).str.replace("-IR", "", regex=False)
    hit = df[(inst == str(row["instrument"])) & (filt == row["filt"])]
    if hit.empty:
        return np.nan, np.nan
    dt = np.abs(hit["Times"].astype(float) - float(row["times_gcn"]))
    dt = np.minimum(dt, np.abs(hit["Times"].astype(float) - float(row["times_fit"])))
    j = dt.idxmin()
    if dt.loc[j] > time_tol:
        return np.nan, np.nan
    mag_v = np.nan
    if mag_col in hit.columns and pd.notna(hit.loc[j, mag_col]):
        mag_v = float(hit.loc[j, mag_col])
    flux_v = np.nan
    if flux_col and flux_col in hit.columns and pd.notna(hit.loc[j, flux_col]):
        flux_v = float(hit.loc[j, flux_col])
    return mag_v, flux_v


def optional_csv(data_dir, name):
    if not name:
        return None
    path = data_dir / name
    if not path.exists():
        print(f"WARNING: optional file not found: {path}")
        return None
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def run_audit(cfg, data_dir):
    grb = cfg["grb"]
    t0 = Time(cfg["t0"], format="isot", scale="utc")
    redshift = float(cfg["redshift"])
    ebv_sf11 = float(cfg["ebv_sf11"])
    rv = float(cfg.get("rv", 3.1))
    paper_alambda = cfg.get("paper_alambda") or {}
    paper_aigm = cfg.get("paper_aigm") or {}
    irsa_alambda = cfg.get("irsa_alambda") or {}

    src = source_table(cfg)
    bands = sorted(set(src["filt"].astype(str)))
    igm = Inoue14()
    curves = load_filters(bands)

    times_mjd = (src["mjd"] - t0.mjd) * 86400.0
    src["times_from_mjd"] = times_mjd
    src["times_fit"] = np.where(src["mjd"].notna(), np.round(times_mjd), src["times_gcn"])

    records = []
    for _, row in src.iterrows():
        band = str(row["filt"])
        mag_rep = float(row["mag"])
        vega_off = VEGA_TO_AB.get(band, 0.0) if str(row["system"]).startswith("Vega") else 0.0
        mag_ab = mag_rep + vega_off
        a_f99 = galactic_alambda_f99(band, ebv_sf11, rv)
        a_irsa = irsa_alambda.get(band, np.nan)
        a_paper = paper_alambda.get(band, np.nan)
        t_pivot = igm_transmission_pivot(igm, band, redshift)
        t_filt = igm_transmission_filter(igm, band, curves, redshift)
        a_igm_pivot = float(t_to_a(t_pivot)) if np.isfinite(t_pivot) else np.nan
        a_igm_filt = float(t_to_a(t_filt)) if np.isfinite(t_filt) else np.nan
        if band in paper_aigm:
            a_igm_paper = paper_aigm[band]
        elif band in RED_BANDS_DEFAULT_AIGM0:
            a_igm_paper = 0.0
        else:
            a_igm_paper = np.nan

        a_gal_for_paper = a_paper if np.isfinite(a_paper) else (a_f99 if np.isfinite(a_f99) else 0.0)
        a_igm_for_recon = a_igm_filt if np.isfinite(a_igm_filt) else a_igm_pivot
        if not np.isfinite(a_igm_for_recon):
            a_igm_for_recon = 0.0
        mag_gal = mag_ab - (a_f99 if np.isfinite(a_f99) else 0.0)
        mag_gal_igm = mag_gal - a_igm_for_recon
        mag_paper = mag_ab - a_gal_for_paper - (a_igm_paper if np.isfinite(a_igm_paper) else 0.0)

        flux_raw = float(ab_to_mjy(mag_ab))
        flux_gal = float(ab_to_mjy(mag_gal))
        flux_gal_igm = float(ab_to_mjy(mag_gal_igm))
        flux_paper = float(ab_to_mjy(mag_paper))
        mag_err = row["mag_err"]
        if pd.isna(mag_err):
            flux_err_gal_igm = flux_gal_igm / 3.0
            flux_err_paper = flux_paper / 3.0
        else:
            flux_err_gal_igm = float(magerr_to_fluxerr(flux_gal_igm, mag_err))
            flux_err_paper = float(magerr_to_fluxerr(flux_paper, mag_err))

        records.append({
            **row.to_dict(),
            "vega_to_ab_offset": vega_off,
            "mag_AB": mag_ab,
            "A_lambda_F99": a_f99,
            "A_lambda_IRSA": a_irsa,
            "A_lambda_paper": a_paper,
            "T_IGM_pivot": t_pivot,
            "A_IGM_pivot": a_igm_pivot,
            "T_IGM_filter": t_filt,
            "A_IGM_filter": a_igm_filt,
            "A_IGM_paper": a_igm_paper,
            "mag_AB_Galcorr": mag_gal,
            "mag_AB_Gal_IGMcorr": mag_gal_igm,
            "mag_AB_paper_corr": mag_paper,
            "flux_mJy_uncorr_AB": flux_raw,
            "flux_mJy_Galcorr": flux_gal,
            "flux_mJy_Gal_IGMcorr": flux_gal_igm,
            "fluxerr_mJy_Gal_IGMcorr": flux_err_gal_igm,
            "flux_mJy_paper_corr": flux_paper,
            "fluxerr_mJy_paper_corr": flux_err_paper,
            "freq_Hz": FREQ_HZ.get(band, C_A_S / PIVOT_AA[band] if band in PIVOT_AA else np.nan),
        })

    audit = pd.DataFrame(records)

    fit_path = data_dir / cfg["fitting_csv"] if cfg.get("fitting_csv") else None
    full_path = data_dir / cfg["full_corr_csv"] if cfg.get("full_corr_csv") else None
    fit = load_fit_optical(fit_path) if fit_path and fit_path.exists() else None
    full = load_fit_optical(full_path) if full_path and full_path.exists() else None
    phot = optional_csv(data_dir, cfg.get("photometry_csv"))
    phot_ext = optional_csv(data_dir, cfg.get("photometry_ext_csv"))
    phot_ext2 = optional_csv(data_dir, cfg.get("photometry_ext2_csv"))

    fit_flux, fit_err, fit_ul, fit_t, fit_filt, fit_inst = [], [], [], [], [], []
    full_flux, full_t, full_filt, full_freq = [], [], [], []
    dflux, dflux_paper, status = [], [], []
    phot_mags, ext_mag, ext_flux, ext2_mag, ext2_flux = [], [], [], [], []

    for _, row in audit.iterrows():
        mfit = match_fit(row, fit)
        mfull = match_fit(row, full) if bool(row.get("fit_match", True)) or str(row.get("instrument")) == "Swift/UVOT" else None
        # UVOT is omitted from the fit but may still be present in full_corr.
        if str(row.get("instrument")) == "Swift/UVOT":
            mfull = match_fit({**row.to_dict(), "fit_match": True}, full)

        if mfit is None:
            fit_flux.append(np.nan)
            fit_err.append(np.nan)
            fit_ul.append("")
            fit_t.append(np.nan)
            fit_filt.append("")
            fit_inst.append("")
        else:
            fit_flux.append(float(mfit["Fluxes"]))
            fit_err.append(float(mfit["FluxErrs"]))
            fit_ul.append(str(mfit["UL"]))
            fit_t.append(float(mfit["Times"]))
            fit_filt.append(str(mfit["Filt"]))
            fit_inst.append(str(mfit["Instrument"]))
        full_flux.append(np.nan if mfull is None else float(mfull["Fluxes"]))
        full_t.append(np.nan if mfull is None else float(mfull["Times"]))
        full_filt.append("" if mfull is None else str(mfull["Filt"]))
        full_freq.append(np.nan if mfull is None else float(mfull["Freqs"]))

        pm, _ = nearest_phot(phot, row, "AB") if phot is not None and bool(row.get("fit_match", True)) else (np.nan, np.nan)
        em, ef = nearest_phot(phot_ext, row, "AB", "Fluxes") if phot_ext is not None and bool(row.get("fit_match", True)) else (np.nan, np.nan)
        e2m, e2f = nearest_phot(phot_ext2, row, "AB", "Fluxes") if phot_ext2 is not None and bool(row.get("fit_match", True)) else (np.nan, np.nan)
        phot_mags.append(pm)
        ext_mag.append(em)
        ext_flux.append(ef)
        ext2_mag.append(e2m)
        ext2_flux.append(e2f)

        if mfit is None:
            dflux.append(np.nan)
            dflux_paper.append(np.nan)
            reason = str(row.get("omit_reason") or "").strip()
            if str(row.get("instrument")) == "Swift/UVOT" and mfull is not None:
                paperf = row["flux_mJy_paper_corr"]
                rel = abs(float(mfull["Fluxes"]) - paperf) / paperf if paperf else np.nan
                if rel < 0.02:
                    status.append("UVOT omitted from fitting CSV; full_corr matches paper Gal+IGM flux to <2%")
                else:
                    status.append(
                        "UVOT omitted from fitting CSV; full_corr flux="
                        f"{float(mfull['Fluxes']):.6g} mJy vs paper-corrected "
                        f"{paperf:.6g} mJy"
                    )
            elif reason:
                status.append(reason)
            else:
                status.append("no match in fitting CSV")
        else:
            recon = row["flux_mJy_Gal_IGMcorr"]
            paperf = row["flux_mJy_paper_corr"]
            dflux.append(float(mfit["Fluxes"]) - recon)
            dflux_paper.append(float(mfit["Fluxes"]) - paperf)
            rel = abs(float(mfit["Fluxes"]) - paperf) / paperf if paperf else np.nan
            rel2 = abs(float(mfit["Fluxes"]) - recon) / recon if recon else np.nan
            notes = []
            if rel < 0.02:
                notes.append("matches paper-table correction to <2%")
            elif rel2 < 0.02:
                notes.append("matches independent Gal+IGM reconstruction to <2%")
            else:
                notes.append("fitting flux differs from reconstruction")
            if str(mfit["UL"]) != str(row["ul"]):
                notes.append(f"UL flag fitting={mfit['UL']} vs source={row['ul']}")
            if mfull is not None and str(mfull["Filt"]) != str(row["filt"]):
                notes.append(f"full_corr remapped filter {row['filt']}->{mfull['Filt']}")
            status.append("; ".join(notes))

    audit["photometry_csv_mag"] = phot_mags
    audit["fit_Times"] = fit_t
    audit["fit_Filt"] = fit_filt
    audit["fit_Instrument"] = fit_inst
    audit["fit_Fluxes_mJy"] = fit_flux
    audit["fit_FluxErrs_mJy"] = fit_err
    audit["fit_UL"] = fit_ul
    audit["full_corr_Fluxes_mJy"] = full_flux
    audit["full_corr_Filt"] = full_filt
    audit["full_corr_Freqs"] = full_freq
    audit["photometry_ext_mag"] = ext_mag
    audit["photometry_ext_flux_mJy"] = ext_flux
    audit["photometry_ext2_mag"] = ext2_mag
    audit["photometry_ext2_flux_mJy"] = ext2_flux
    audit["delta_fit_minus_recon_mJy"] = dflux
    audit["delta_fit_minus_paper_mJy"] = dflux_paper
    audit["comparison_status"] = status

    cols = [
        "times_gcn", "times_from_mjd", "times_fit", "mjd", "filt", "freq_Hz",
        "instrument", "gcn", "system", "ul", "mag", "mag_err",
        "photometry_csv_mag", "vega_to_ab_offset", "mag_AB",
        "A_lambda_F99", "A_lambda_IRSA", "A_lambda_paper",
        "T_IGM_pivot", "A_IGM_pivot", "T_IGM_filter", "A_IGM_filter", "A_IGM_paper",
        "mag_AB_Galcorr", "mag_AB_Gal_IGMcorr", "mag_AB_paper_corr",
        "flux_mJy_uncorr_AB", "flux_mJy_Galcorr", "flux_mJy_Gal_IGMcorr",
        "fluxerr_mJy_Gal_IGMcorr", "flux_mJy_paper_corr", "fluxerr_mJy_paper_corr",
        "fit_Times", "fit_Filt", "fit_Instrument", "fit_Fluxes_mJy", "fit_FluxErrs_mJy",
        "fit_UL", "full_corr_Fluxes_mJy", "full_corr_Filt", "full_corr_Freqs",
        "photometry_ext_mag", "photometry_ext_flux_mJy",
        "photometry_ext2_mag", "photometry_ext2_flux_mJy",
        "delta_fit_minus_recon_mJy",
        "delta_fit_minus_paper_mJy", "comparison_status", "notes",
    ]
    out = audit[cols].copy()
    out_name = cfg.get("output_csv") or f"{grb}_optical_flux_audit.csv"
    out_path = data_dir / out_name
    out.to_csv(out_path, index=False, float_format="%.8g")
    print(f"Wrote {out_path} ({len(out)} rows)")

    print(f"\n=== Filter-averaged IGM at z={redshift} ===")
    for band in bands:
        tp = igm_transmission_pivot(igm, band, redshift)
        tf = igm_transmission_filter(igm, band, curves, redshift)
        print(
            f"{band:6s} T_pivot={tp:.4f} A_pivot={float(t_to_a(tp)) if np.isfinite(tp) else np.nan:.3f}  "
            f"T_filt={tf:.4f} A_filt={float(t_to_a(tf)) if np.isfinite(tf) else np.nan:.3f}  "
            f"A_paper={paper_aigm.get(band, 0.0):.3f}  "
            f"A_F99={galactic_alambda_f99(band, ebv_sf11, rv):.3f}  "
            f"A_paperGal={paper_alambda.get(band, np.nan)}"
        )

    if fit is not None:
        print("\n=== Comparison with fitting CSV ===")
        matched = out[out["fit_Fluxes_mJy"].notna()]
        if len(matched):
            print(matched[["times_fit", "filt", "instrument", "mag", "mag_AB",
                           "flux_mJy_paper_corr", "flux_mJy_Gal_IGMcorr", "fit_Fluxes_mJy",
                           "delta_fit_minus_paper_mJy", "comparison_status"]].to_string(index=False))
        print("\n=== Unmatched / flagged ===")
        unmatched = out[out["fit_Fluxes_mJy"].isna()]
        if len(unmatched):
            print(unmatched[["times_fit", "filt", "instrument", "gcn",
                             "comparison_status"]].to_string(index=False))
    return out_path


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grb", help="GRB name; loads data/<grb>/optical_audit.yaml")
    p.add_argument("--config", help="Path to a GRB optical-audit YAML config")
    p.add_argument("--data-dir", help="Override the data directory (default: data/<grb>)")
    return p.parse_args()


def main():
    args = parse_args()
    cfg_path = resolve_config_path(args)
    cfg = load_config(cfg_path)
    data_dir = Path(args.data_dir).expanduser().resolve() if args.data_dir else (ROOT / "data" / cfg["grb"])
    run_audit(cfg, data_dir)


if __name__ == "__main__":
    main()

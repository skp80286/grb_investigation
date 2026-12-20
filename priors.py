"""
Prior definitions for GRB jet modeling with multinest.
"""

# Dirty fireball priors
priors_dirty_fireball = {
    # Isotropic equivalent energy [erg] — dirty fireballs can still be energetic
    "loge0": {"low": 50, "high": 54},
    # Magnetic field equipartition fraction — typically low in dirty fireballs
    "logepsb": {"low": -5, "high": -1},
    # Electron equipartition fraction — moderate range
    "logepse": {"low": -2.0, "high": -0.5},
    # ISM number density [cm^-3] — dirty fireballs often in denser environments
    "logn0": {"low": -2.0, "high": 1.0},
    # Half-opening angle of jet core [rad] — broader jets common with low Γ₀
    "logthc": {"low": -1.5, "high": -0.3},  # ~0.03–0.5 rad (~2°–30°)
    # Viewing angle [rad]
    "logthv": {"low": -2.0, "high": 0.0},  # ~0.01–1.0 rad
    # Electron spectral index — steeper spectrum expected in dirty fireballs
    "p": {"low": 2.01, "high": 3.0},
    # Jet structure power-law index (structured jet)
    "s": {"low": 1, "high": 6},
    # log initial Lorentz factor — KEY: dirty fireball is low Γ₀
    "loglf": {"low": 1.0, "high": 3.0},  # Γ₀ ~ 10–100
    # Wind-like medium parameter (if using wind medium A*)
    "logA": {"low": 0, "high": 0},
}

# Structured off-axis priors (example ranges for a structured/off-axis jet)
priors_structured_offaxis = {
    "loge0": {"low": 52, "high": 55},
    "logepsb": {"low": -6, "high": -2},
    "logepse": {"low": -2.5, "high": -0.5},
    "logn0": {"low": -4.0, "high": 1.0},
    "logthc": {"low": -3.0, "high": -0.5},  # radians
    "logthv": {"low": -0.5, "high": 0.0},
    "p": {"low": 2.01, "high": 2.5},
    "s": {"low": 2, "high": 8},
    "loglf": {"low": 2.0, "high": 8.0},
    "logA": {"low": 0, "high": 0},
}

# Generic priors for a broad class of GRBs
priors_generic = {
    # Isotropic equivalent energy [erg] — wide range to accommodate various energies
    "loge0": {"low": 49, "high": 58},
    # Magnetic field equipartition fraction
    "logepsb": {"low": -6, "high": -1},
    # Electron equipartition fraction
    "logepse": {"low": -2.5, "high": -0.3},
    # ISM number density [cm^-3]
    "logn0": {"low": -3.0, "high": 1.0},
    # Half-opening angle of jet core [rad]
    "logthc": {"low": -1.76, "high": -0.2},  # ~0.003–0.6 rad
    # Viewing angle [rad]
    "logthv": {"low": -5.0, "high": 0.497},  # ~..–3 rad
    # Electron spectral index
    "p": {"low": 2.01, "high": 3.5},
    # Jet structure power-law index
    "s": {"low": 1, "high": 8},
    # log initial Lorentz factor
    "loglf": {"low": 1.0, "high": 4.0},  # Γ₀ ~ 10–10,000
    # Wind-like medium parameter
    "logA": {"low": 0, "high": 0},
}

# Generic priors for a broad class of GRBs
priors_generic_highb = {
    # Isotropic equivalent energy [erg] — wide range to accommodate various energies
    "loge0": {"low": 49, "high": 58},
    # Magnetic field equipartition fraction
    "logepsb": {"low": -2.0, "high": -0.5},
    # Electron equipartition fraction
    "logepse": {"low": -2.5, "high": -0.3},
    # ISM number density [cm^-3]
    "logn0": {"low": -3.0, "high": 1.0},
    # Half-opening angle of jet core [rad]
    "logthc": {"low": -1.76, "high": -0.2},  # ~0.003–0.6 rad
    # Viewing angle [rad]
    "logthv": {"low": -5.0, "high": 0.497},  # ~0.003–3 rad
    # Electron spectral index
    "p": {"low": 2.5, "high": 3.5},
    # Jet structure power-law index
    "s": {"low": 1, "high": 8},
    # log initial Lorentz factor
    "loglf": {"low": 1.0, "high": 4.0},  # Γ₀ ~ 10–10,000
    # Wind-like medium parameter
    "logA": {"low": 0, "high": 0},
}

priors_generic_wind = {
    # Isotropic equivalent energy [erg] — wide range to accommodate various energies
    "loge0": {"low": 49, "high": 58},
    # Magnetic field equipartition fraction
    "logepsb": {"low": -6, "high": -1},
    # Electron equipartition fraction
    "logepse": {"low": -2.5, "high": -0.3},
    # ISM number density [cm^-3]. Set to 0 for pure wind.
    "n0": {"low": 0.0, "high": 0.0},
    # Half-opening angle of jet core [rad]
    "logthc": {"low": -1.76, "high": -0.2},  # ~0.003–0.6 rad
    # Viewing angle [rad]
    "logthv": {"low": -5.0, "high": 0.497},  # ~0.003–3 rad
    # Electron spectral index
    "p": {"low": 2.01, "high": 3.5},
    # Jet structure power-law index
    "s": {"low": 1, "high": 8},
    # log initial Lorentz factor
    "loglf": {"low": 1.0, "high": 4.0},  # Γ₀ ~ 10–10,000
    # Wind-like medium parameter
    "logA": {"low": -10.0, "high": 10.0},  # Wind medium strongly motivated
    # Wind density slope, n ∝ r^{-k_m}
    "k_m": {"low": 1.0, "high": 3.0},
}
priors_generic_wind_fixe = {
    # Isotropic equivalent energy [erg] — wide range to accommodate various energies
    "loge0": {"low": 49, "high": 58},
    # Magnetic field equipartition fraction
    "logepsb": {"low": -6, "high": -1},
    # Electron equipartition fraction
    "logepse": {"low": -1.0, "high": -1.0},
    # ISM number density [cm^-3]. Set to 0 for pure wind.
    "n0": {"low": 0.0, "high": 0.0},
    # Half-opening angle of jet core [rad]
    "logthc": {"low": -1.76, "high": -0.2},  # ~0.003–0.6 rad
    # Viewing angle [rad]
    "logthv": {"low": -5.0, "high": 0.497},  # ~0.003–3 rad
    # Electron spectral index
    "p": {"low": 2.01, "high": 3.5},
    # Jet structure power-law index
    "s": {"low": 1, "high": 8},
    # log initial Lorentz factor
    "loglf": {"low": 1.0, "high": 4.0},  # Γ₀ ~ 10–10,000
    # Wind-like medium parameter
    "logA": {"low": -10.0, "high": 10.0},  # Wind medium strongly motivated
    # Wind density slope, n ∝ r^{-k_m}
    "k_m": {"low": 1.0, "high": 3.0},
}

priors_generic_ism_plus_wind = {
    # Isotropic equivalent energy [erg] — wide range to accommodate various energies
    "loge0": {"low": 49, "high": 56},
    # Magnetic field equipartition fraction
    "logepsb": {"low": -6, "high": -1},
    # Electron equipartition fraction
    "logepse": {"low": -2.5, "high": -0.3},
    # ISM number density [cm^-3]
    "logn0": {"low": -3.0, "high": 1.0},
    # Half-opening angle of jet core [rad]
    "logthc": {"low": -2.5, "high": -0.2},  # ~0.003–0.6 rad
    # Viewing angle [rad]
    "logthv": {"low": -5.0, "high": 0.497},  # ~0.003–3 rad
    # Electron spectral index
    "p": {"low": 2.01, "high": 3.5},
    # Jet structure power-law index
    "s": {"low": 1, "high": 8},
    # log initial Lorentz factor
    "loglf": {"low": 1.0, "high": 4.0},  # Γ₀ ~ 10–10,000
    # Wind-like medium parameter
    "logA": {"low": -10.0, "high": 10.0},  # Wind medium strongly motivated
    # Wind density slope, n ∝ r^{-k_m}
    "k_m": {"low": 1.0, "high": 3.0},
}

priors_onax = {
    # Isotropic equivalent energy [erg] — wide range to accommodate various energies
    "loge0": {"low": 49, "high": 56},
    # Magnetic field equipartition fraction
    "logepsb": {"low": -6, "high": -1},
    # Electron equipartition fraction
    "logepse": {"low": -2.5, "high": -0.3},
    # ISM number density [cm^-3]
    "logn0": {"low": -3.0, "high": 1.0},
    # Half-opening angle of jet core [rad]
    "logthc": {"low": -2.5, "high": -0.2},  # ~0.003–0.6 rad
    # Viewing angle [rad]
    "logthv": {"low": -5.0, "high": 0.497},
    # On axis
    "logksi": {"low": -2.0, "high": -0.01},
    # Electron spectral index
    "p": {"low": 2.01, "high": 3.0},
    # Jet structure power-law index
    "s": {"low": 1, "high": 8},
    # log initial Lorentz factor
    "loglf": {"low": 1.0, "high": 4.0},  # Γ₀ ~ 10–10,000
    # Wind-like medium parameter
    "logA": {"low": 0, "high": 0},
}

# classical tophat long GRB
priors_tophat = {
    "loge0": {"low": 51, "high": 55},
    "logepsb": {"low": -5, "high": -1},
    "logepse": {"low": -2.0, "high": -0.5},
    "logn0": {"low": -4.0, "high": 1.0},
    "logthc": {"low": -1.5, "high": -0.5},  # ~0.03–0.3 rad
    "logthv": {"low": -3.0, "high": -1.0},  # On-axis: thv << thc
    "p": {"low": 2.01, "high": 2.8},
    "s": {"low": 0.0, "high": 0.0},
    "loglf": {"low": 2.0, "high": 4.0},
    "logA": {"low": -10.0, "high": 10.0},
    "k_m": {"low": 1.0, "high": 3.0},
}

# short GRB
priors_sgrb = {
    "loge0": {"low": 49, "high": 53},  # Less energetic than LGRBs
    "logepsb": {"low": -5, "high": -1},
    "logepse": {"low": -2.0, "high": -0.5},
    "logn0": {"low": -6.0, "high": -1.0},  # KEY: very low ISM density
    "logthc": {"low": -2.0, "high": -0.8},  # Narrow jet ~0.01–0.16 rad
    "logthv": {"low": -2.0, "high": 0.0},
    "p": {"low": 2.0, "high": 2.6},
    "s": {"low": 1.0, "high": 6.0},
    "loglf": {"low": 2.0, "high": 4.0},  # High Γ₀; clean fireball
    "logA": {"low": -10.0, "high": 10.0},  # ISM favoured; low wind
    "k_m": {"low": 1.0, "high": 3.0},
}

# Ultra-long GRB
priors_ulgrb = {
    "loge0": {"low": 51, "high": 56},  # High total energy; long engine
    "logepsb": {"low": -4, "high": -1},
    "logepse": {"low": -2.0, "high": -0.5},
    "logn0": {"low": -2.0, "high": 2.0},  # Dense wind from BSG progenitor
    "logthc": {"low": -1.5, "high": -0.3},  # Wide jet; slower, wider outflow
    "logthv": {"low": -3.0, "high": -0.2},  # On-axis: thv << thc
    "p": {"low": 2.0, "high": 3.0},
    "s": {"low": 1.0, "high": 5.0},
    "loglf": {"low": 1.5, "high": 2.5},  # Moderate Γ₀; not ultra-clean
    "logA": {"low": -10.0, "high": 10.0},  # Wind medium strongly motivated
    "k_m": {"low": 1.0, "high": 3.0},
}

priors_collapsar = {
    "loge0": {"low": 51, "high": 56},
    "logepsb": {"low": -4, "high": -1},
    "logepse": {"low": -2.0, "high": -0.5},
    "logn0": {"low": -1.0, "high": 2.0},  # Dense wind-shaped CSM
    "logthc": {"low": -1.5, "high": -0.5},
    "logthv": {"low": -2.5, "high": -0.5},
    "p": {"low": 2.1, "high": 2.8},
    "s": {"low": 1.0, "high": 6.0},
    "loglf": {"low": 2.0, "high": 2.8},
    "logA": {"low": 0.0, "high": 2.0},  # KEY: strong wind A* ~ 1–100
    "k_m": {"low": 1.0, "high": 3.0},
}

# Low-luminosity GRB (LLGRB)
priors_llgrb = {
    "loge0": {"low": 48, "high": 51},  # KEY: sub-energetic ~10^48–10^51
    "logepsb": {"low": -3, "high": -0.5},  # Higher εB plausible
    "logepse": {"low": -1.5, "high": -0.3},
    "logn0": {"low": -1.0, "high": 2.0},  # Dense local environment
    "logthc": {"low": -1.0, "high": 0.0},  # Wide jet / quasi-spherical
    "logthv": {"low": -1.5, "high": 0.2},  # Can be viewed at wide angles
    "p": {"low": 2.1, "high": 3.2},  # Steeper spectra observed
    "s": {"low": 1.0, "high": 4.0},
    "loglf": {"low": 0.5, "high": 1.5},  # KEY: Γ₀ ~ 3–30; mildly relativistic
    "logA": {"low": -10.0, "high": 10.0},
    "k_m": {"low": 1.0, "high": 3.0},
}

# classical tophat long GRB
priors_230812B = {
    "loge0": {"low": 51, "high": 55},
    "logepsb": {"low": -5, "high": -1},
    "logepse": {"low": -1.5, "high": -0.5},
    "logn0": {"low": -4.0, "high": 1.0},
    "logthc": {"low": -1.5, "high": -0.2},  #
    "logthv": {"low": -3.0, "high": -0.2},  # On-axis: thv << thc
    "p": {"low": 2.48, "high": 2.48},  # Fixed
    "s": {"low": 0.0, "high": 0.0},
    "loglf": {"low": 1, "high": 4},
    "logA": {"low": 0, "high": 0},
}

priors_230812B_ism_spec = {
    "loge0": {"low": 53.0, "high": 54.5},
    "logepsb": {"low": -5, "high": -1},
    "logepse": {"low": -2.0, "high": -0.5},
    "logn0": {"low": -5.0, "high": 1.0},
    "logthc": {"low": -1.5, "high": -0.4},  #
    "logthv": {"low": -2.1, "high": -0.5},  # On-axis: thv << thc
    "p": {"low": 2.6, "high": 2.6},  # Fixed
    "s": {"low": 0.0, "high": 0.0},
    "loglf": {"low": 1, "high": 4},
    "logA": {"low": 0, "high": 0},
}

priors_230812B_wind_spec = {
    "loge0": {"low": 53.52, "high": 53.52},
    "logepsb": {"low": -5, "high": -1},
    "logepse": {"low": -1.0, "high": -1.0},
    "n0": {"low": 0.0, "high": 0.0},
    "logthc": {"low": -1.5, "high": -0.2},  #
    "logthv": {"low": -3.0, "high": -0.2},  # On-axis: thv << thc
    "p": {"low": 2.48, "high": 2.48},  # Fixed
    "s": {"low": 0.0, "high": 0.0},
    "loglf": {"low": 1, "high": 4},
    "logA": {"low": -3, "high": 0.5},
    "k_m": {"low": 0.5, "high": 2.0},
}

priors_230812B_wind_jetsimpy = {
    "loge0": {"low": 51, "high": 55},
    "logepsb": {"low": -5, "high": -1},
    "logepse": {"low": -1.5, "high": -0.5},
    "logn0": {"low": -4.0, "high": 1.0},
    "logthc": {"low": -1.5, "high": -0.2},  #
    "logthv": {"low": -3.0, "high": -0.2},  # On-axis: thv << thc
    "p": {"low": 2.6, "high": 2.6},  # Fixed
    "s": {"low": 0.0, "high": 0.0},
    "loglf": {"low": 1, "high": 4},
    "logA": {"low": -2, "high": 0.5},
}

priors_230812B_wind_vegas = {
    "loge0": {"low": 52, "high": 54},
    "logepsb": {"low": -5, "high": -1},
    "logepse": {"low": -1.0, "high": -1.0},
    "n0": {"low": 0.0, "high": 0.0},
    "logthc": {"low": -1.5, "high": -0.2},  #
    "logthv": {"low": -3.0, "high": -0.2},  # On-axis: thv << thc
    "p": {"low": 2.1, "high": 2.8},  # Fixed
    "s": {"low": 0.0, "high": 0.0},
    "loglf": {"low": 1, "high": 4},
    "logA": {"low": -3, "high": 0.5},
    "k_m": {"low": 0.5, "high": 2.0},
}
#
priors_250916A = {
    "loge0": {"low": 53, "high": 55},
    "logepsb": {"low": -8, "high": -1},
    "logepse": {"low": -1.5, "high": -0.8},
    "logn0": {"low": -2.0, "high": 0.0},
    "logthc": {"low": -3.0, "high": -0.5},
    "logthv": {"low": -5.0, "high": -0.5},
    "p": {"low": 2.01, "high": 3.0},
    "s": {"low": 1.0, "high": 8.0},
    "loglf": {"low": 2.63, "high": 2.63},
    "logA": {"low": 0, "high": 0},
}

priors_250916A_perfonax = {
    "loge0": {"low": 53, "high": 55},
    "logepsb": {"low": -8, "high": -1},
    "logepse": {"low": -1.5, "high": -0.8},
    "logn0": {"low": -2.0, "high": 0.0},
    "logthc": {"low": -3.0, "high": -0.5},
    "thv": {"low": 0.0, "high": 0.0},
    "p": {"low": 2.01, "high": 3.0},
    "s": {"low": 1.0, "high": 8.0},
    "loglf": {"low": 2.63, "high": 2.63},
    "logA": {"low": 0, "high": 0},
}

priors_250916A_gam2 = {
    "loge0": {"low": 53, "high": 55},
    "logepsb": {"low": -8, "high": -1},
    "logepse": {"low": -1.5, "high": -0.8},
    "logn0": {"low": -2.0, "high": 0.0},
    "logthc": {"low": -3.0, "high": -0.5},
    "logthv": {"low": -5.0, "high": -0.5},
    "p": {"low": 2.01, "high": 3.0},
    "s": {"low": 1.0, "high": 8.0},
    "loglf": {"low": 2.0, "high": 2.0},
    "logA": {"low": 0, "high": 0},
}
priors_250916A_gam3 = {
    "loge0": {"low": 53, "high": 55},
    "logepsb": {"low": -8, "high": -1},
    "logepse": {"low": -1.5, "high": -0.8},
    "logn0": {"low": -2.0, "high": 0.0},
    "logthc": {"low": -3.0, "high": -0.5},
    "logthv": {"low": -5.0, "high": -0.5},
    "p": {"low": 2.01, "high": 3.0},
    "s": {"low": 1.0, "high": 8.0},
    "loglf": {"low": 3.0, "high": 3.0},
    "logA": {"low": 0, "high": 0},
}

priors_250916A_gam5 = {
    "loge0": {"low": 53, "high": 55},
    "logepsb": {"low": -8, "high": -1},
    "logepse": {"low": -1.5, "high": -0.8},
    "logn0": {"low": -2.0, "high": 0.0},
    "logthc": {"low": -3.0, "high": -0.5},
    "logthv": {"low": -5.0, "high": -0.5},
    "p": {"low": 2.01, "high": 3.0},
    "s": {"low": 1.0, "high": 8.0},
    "loglf": {"low": 5.0, "high": 5.0},
    "logA": {"low": 0, "high": 0},
}
priors_250916A_Gamma = {
    "loge0": {"low": 51, "high": 56},
    "logepsb": {"low": -8, "high": -1},
    "logepse": {"low": -2.5, "high": -0.8},
    "logn0": {"low": -2.0, "high": 0.0},
    "logthc": {"low": -3.0, "high": -0.5},
    "logthv": {"low": -5.0, "high": -0.5},
    "p": {"low": 2.01, "high": 3.0},
    "s": {"low": 1.0, "high": 8.0},
    "loglf": {"low": 2.0, "high": 10.0},
    "logA": {"low": 0, "high": 0},
}

priors_250916A_onax = {
    "loge0": {"low": 53, "high": 55},
    "logepsb": {"low": -8, "high": -1},
    "logepse": {"low": -2.5, "high": -0.8},
    "logn0": {"low": -2.0, "high": 0.0},
    "logthc": {"low": -3.0, "high": -0.5},
    "logthv": {"low": -6.0, "high": -3},
    "p": {"low": 2.01, "high": 3.0},
    "s": {"low": 1.0, "high": 8.0},
    "loglf": {"low": 2.0, "high": 10.0},
    "logA": {"low": 0, "high": 0},
}

priors_250916A_offax = {
    "loge0": {"low": 51, "high": 56},
    "logepsb": {"low": -8, "high": -1},
    "logepse": {"low": -2.5, "high": -0.8},
    "logn0": {"low": -2.0, "high": 0.0},
    "logthc": {"low": -3.0, "high": -0.5},  # radians
    "logthv": {"low": -0.5, "high": 0.0},
    "p": {"low": 2.01, "high": 3.0},
    "s": {"low": 1.0, "high": 8.0},
    "loglf": {"low": 2.0, "high": 10.0},
    "logA": {"low": 0, "high": 0},
}

priors_250916A_offax1 = {
    "loge0": {"low": 51, "high": 56},
    "logepsb": {"low": -8, "high": -1},
    "logepse": {"low": -2.5, "high": -0.8},
    "logn0": {"low": -2.0, "high": 0.0},
    "logthc": {"low": -3.0, "high": -0.3},  # radians
    "logthv": {"low": -0.5, "high": 0.0},
    "p": {"low": 2.01, "high": 2.8},
    "s": {"low": 1.0, "high": 8.0},
    "loglf": {"low": 2.0, "high": 10.0},
    "logA": {"low": 0, "high": 0},
}

priors_250916A_offax_ksi = {
    "loge0": {"low": 53, "high": 55},
    "logepsb": {"low": -8, "high": -1},
    "logepse": {"low": -2.5, "high": -0.8},
    "logn0": {"low": -2.0, "high": 0.0},
    "logthc": {"low": -3.0, "high": -1.0},  # radians
    "logthv": {"low": -3.0, "high": 0.0},  # radians
    "logksi": {"low": 0.0, "high": 2.0},
    "p": {"low": 2.01, "high": 3.0},
    "s": {"low": 1.0, "high": 8.0},
    "loglf": {"low": 1.0, "high": 10.0},
    "logA": {"low": 0, "high": 0},
}

priors_250916A_onax_ksi = {
    "loge0": {"low": 53, "high": 55},
    "logepsb": {"low": -8, "high": -1},
    "logepse": {"low": -1.5, "high": -0.8},
    "logn0": {"low": -2.0, "high": 0.0},
    "logthc": {"low": -3.0, "high": -0.5},
    "logthv": {"low": -3.0, "high": 0.0},  # radians
    "logksi": {"low": -2.0, "high": 0.0},
    "p": {"low": 2.01, "high": 3.0},
    "s": {"low": 1.0, "high": 8.0},
    "loglf": {"low": 2.63, "high": 2.63},
    "logA": {"low": 0, "high": 0},
}

priors_250916A_onax_gam3 = {
    "loge0": {"low": 51, "high": 56},
    "logepsb": {"low": -8, "high": -1},
    "logepse": {"low": -2.5, "high": -0.8},
    "logn0": {"low": -2.0, "high": 0.0},
    "logthc": {"low": -3.0, "high": -0.5},
    "logthv": {"low": -6.0, "high": -3},
    "p": {"low": 2.01, "high": 3.0},
    "s": {"low": 1.0, "high": 8.0},
    "loglf": {"low": 3.0, "high": 3.0},
    "logA": {"low": 0, "high": 0},
}

priors_250916A_offax_gam3 = {
    "loge0": {"low": 51, "high": 56},
    "logepsb": {"low": -8, "high": -1},
    "logepse": {"low": -2.5, "high": -0.8},
    "logn0": {"low": -2.0, "high": 0.0},
    "logthc": {"low": -3.0, "high": -0.5},  # radians
    "logthv": {"low": -0.5, "high": 0.0},
    "p": {"low": 2.01, "high": 3.0},
    "s": {"low": 1.0, "high": 8.0},
    "loglf": {"low": 3.0, "high": 3.0},
    "logA": {"low": 0, "high": 0},
}

priors_250916A_onax_gam2 = {
    "loge0": {"low": 51, "high": 56},
    "logepsb": {"low": -8, "high": -1},
    "logepse": {"low": -2.5, "high": -0.8},
    "logn0": {"low": -2.0, "high": 0.0},
    "logthc": {"low": -3.0, "high": -0.5},
    "logthv": {"low": -6.0, "high": -3},
    "p": {"low": 2.01, "high": 3.0},
    "s": {"low": 1.0, "high": 8.0},
    "loglf": {"low": 2.0, "high": 2.0},
    "logA": {"low": 0, "high": 0},
}

priors_250916A_offax_gam2 = {
    "loge0": {"low": 51, "high": 56},
    "logepsb": {"low": -8, "high": -1},
    "logepse": {"low": -2.5, "high": -0.8},
    "logn0": {"low": -2.0, "high": 0.0},
    "logthc": {"low": -3.0, "high": -0.5},  # radians
    "logthv": {"low": -0.5, "high": 0.0},
    "p": {"low": 2.01, "high": 3.0},
    "s": {"low": 1.0, "high": 8.0},
    "loglf": {"low": 2.0, "high": 2.0},
    "logA": {"low": 0, "high": 0},
}

priors_250916A_onax_gam10 = {
    "loge0": {"low": 51, "high": 56},
    "logepsb": {"low": -8, "high": -1},
    "logepse": {"low": -2.5, "high": -0.8},
    "logn0": {"low": -2.0, "high": 0.0},
    "logthc": {"low": -3.0, "high": -0.5},
    "logthv": {"low": -6.0, "high": -3},
    "p": {"low": 2.01, "high": 3.0},
    "s": {"low": 1.0, "high": 8.0},
    "loglf": {"low": 10.0, "high": 10.0},
    "logA": {"low": 0, "high": 0},
}

priors_250916A_offax_gam10 = {
    "loge0": {"low": 51, "high": 56},
    "logepsb": {"low": -8, "high": -1},
    "logepse": {"low": -2.5, "high": -0.8},
    "logn0": {"low": -2.0, "high": 0.0},
    "logthc": {"low": -3.0, "high": -0.5},  # radians
    "logthv": {"low": -0.5, "high": 0.0},
    "p": {"low": 2.01, "high": 3.0},
    "s": {"low": 1.0, "high": 8.0},
    "loglf": {"low": 10.0, "high": 10.0},
    "logA": {"low": 0, "high": 0},
}

priors_GRB260924A = {
    # Isotropic equivalent energy [erg] — wide range to accommodate various energies
    "loge0": {"low": 55.0, "high": 57.0},
    # ISM number density [cm^-3]. Set to 0 for pure wind.
    "n0": {"low": 0.0, "high": 0.0},
    # Half-opening angle of jet core [rad]
    "logthc": {"low": -2.2, "high": -0.2},
    # Viewing angle [rad]
    "logthv": {"low": -4.0, "high": -1.5},  # On-axis: thv << thc
    # "logksi": {"low": -2.0, "high": -0.04},
    # Electron spectral index
    "p": {"low": 2.4, "high": 3.0},
    # Jet structure power-law index
    "s": {"low": 1, "high": 6},
    # log initial Lorentz factor
    "loglf": {"low": 2, "high": 3.2},  # Γ₀ ~ 10–10,000
    # Wind-like medium parameter
    "logA": {"low": -2.0, "high": 1},  # Wind medium strongly motivated
    "k_m": {"low": 0, "high": 2.0},
    # "A_V": {"low": 0.0, "high": 2.0},
    # Magnetic field equipartition fraction
    "logepsb": {"low": -5, "high": -1},
    # Electron equipartition fraction
    "logepse": {"low": -1.2, "high": -0.4},
}

priors_GRB260924A_ism = {
    # Isotropic equivalent energy [erg] — wide range to accommodate various energies
    "loge0": {"low": 55.0, "high": 57.0},
    # ISM number density [cm^-3]. Set to 0 for pure wind.
    "logn0": {"low": -5.0, "high": 1.0},
    # Half-opening angle of jet core [rad]
    "logthc": {"low": -2.2, "high": -0.2},
    # Viewing angle [rad]
    "logthv": {"low": -4.0, "high": -1.5},  # On-axis: thv << thc
    # "logksi": {"low": -2.0, "high": -0.04},
    # Electron spectral index
    "p": {"low": 2.4, "high": 3.0},
    # Jet structure power-law index
    "s": {"low": 1, "high": 6},
    # log initial Lorentz factor
    "loglf": {"low": 2, "high": 3.2},  # Γ₀ ~ 10–10,000
    # Wind-like medium parameter
    "A": {"low": 0.0, "high": 0.0},  # Wind medium strongly motivated
    "k_m": {"low": 0, "high": 2.0},
    "A_V": {"low": 0.1, "high": 0.1},
    # Magnetic field equipartition fraction
    "logepsb": {"low": -5, "high": -1},
    # Electron equipartition fraction
    "logepse": {"low": -1.2, "high": -0.4},
}

priors_GRB260924A_hostext = {
    # Isotropic equivalent energy [erg] — wide range to accommodate various energies
    "loge0": {"low": 55.0, "high": 57.0},
    # ISM number density [cm^-3]. Set to 0 for pure wind.
    "n0": {"low": 0.0, "high": 0.0},
    # Half-opening angle of jet core [rad]
    "logthc": {"low": -2.5, "high": -0.2},
    # Viewing angle [rad]
    "logthv": {"low": -4.0, "high": -1.5},  # On-axis: thv << thc
    # "logksi": {"low": -2.0, "high": -0.04},
    # Electron spectral index
    "p": {"low": 2.05, "high": 3.0},
    # Jet structure power-law index
    "s": {"low": 1, "high": 6},
    # log initial Lorentz factor
    "loglf": {"low": 2, "high": 3.2},  # Γ₀ ~ 10–10,000
    # Wind-like medium parameter
    "logA": {"low": -2.0, "high": 1},  # Wind medium strongly motivated
    "k_m": {"low": 0, "high": 2.2},
    "A_V": {"low": 0.0, "high": 2.0},
    # Constant host flux in optical bands [mJy]: 10 nJy - 10 uJy (AB ~30 - 21.4)
    "logFhost": {"low": -5.0, "high": -2.0},
    # Magnetic field equipartition fraction
    "logepsb": {"low": -5, "high": -1},
    # Electron equipartition fraction
    "logepse": {"low": -1.6, "high": -0.4},
}


priors_GRB260924A_hostext_nohost = {
    # Isotropic equivalent energy [erg] — wide range to accommodate various energies
    "loge0": {"low": 55.0, "high": 57.0},
    # ISM number density [cm^-3]. Set to 0 for pure wind.
    "n0": {"low": 0.0, "high": 0.0},
    # Half-opening angle of jet core [rad]
    "logthc": {"low": -2.5, "high": -0.2},
    # Viewing angle [rad]
    "logthv": {"low": -4.0, "high": -1.5},  # On-axis: thv << thc
    # "logksi": {"low": -2.0, "high": -0.04},
    # Electron spectral index
    "p": {"low": 2.05, "high": 3.0},
    # Jet structure power-law index
    "s": {"low": 1, "high": 6},
    # log initial Lorentz factor
    "loglf": {"low": 2, "high": 3.2},  # Γ₀ ~ 10–10,000
    # Wind-like medium parameter
    "logA": {"low": -2.0, "high": 1},  # Wind medium strongly motivated
    "k_m": {"low": 0, "high": 2.2},
    "A_V": {"low": 0.0, "high": 2.0},
    # Magnetic field equipartition fraction
    "logepsb": {"low": -5, "high": -1},
    # Electron equipartition fraction
    "logepse": {"low": -1.6, "high": -0.4},
}

# hostext_nohost with logA and logepse widened below the edges hit in the
# *_hostext*_IGM_HE runs. p stays >= 2.05: VegasAfterglow flux -> 0 as p -> 2.
priors_GRB260924A_nohost_wide = {
    "loge0": {"low": 55.0, "high": 57.0},
    "n0": {"low": 0.0, "high": 0.0},
    "logthc": {"low": -2.5, "high": -0.2},
    "logthv": {"low": -4.0, "high": -1.5},
    "p": {"low": 2.05, "high": 3.0},
    "s": {"low": 1, "high": 6},
    "loglf": {"low": 2, "high": 3.2},
    "logA": {"low": -4.0, "high": 1},
    "k_m": {"low": 0, "high": 2.2},
    "A_V": {"low": 0.0, "high": 2.0},
    "logepsb": {"low": -5, "high": -1},
    "logepse": {"low": -2.5, "high": -0.4},
}

# nohost_wide with Gamma_0 restricted to the LAT pair-opacity range (Gamma_min ~ 600).
priors_GRB260924A_nohost_wide_LATlf = {
    **{k: dict(v) for k, v in priors_GRB260924A_nohost_wide.items()},
    "loglf": {"low": 2.78, "high": 3.5},
}

# nohost_wide with p restricted to the closure-relation value (p ~ 2.8; Fraija et al.).
priors_GRB260924A_nohost_wide_p28 = {
    **{k: dict(v) for k, v in priors_GRB260924A_nohost_wide.items()},
    "p": {"low": 2.7, "high": 3.0},
}

priors_GRB260924A_nohost_wide_p26 = {
    **{k: dict(v) for k, v in priors_GRB260924A_nohost_wide.items()},
    "p": {"low": 2.6, "high": 3.0},
}

# nohost_wide with A_V fixed to 0 and logthc widened to -3. logthv is used for
# free viewing (reference run); logksi = log10(thv/thc) <= 0 with --use_ksi.
priors_GRB260924A_freeview = {
    **{k: dict(v) for k, v in priors_GRB260924A_nohost_wide.items()},
    "logthc": {"low": -3.0, "high": -0.2},
    "logksi": {"low": -2.0, "high": 0.0},
    "A_V": {"low": 0.0, "high": 0.0},
}

priors_GRB260924A_onaxis = {k: dict(v) for k, v in priors_GRB260924A_freeview.items()}

# onaxis with Gamma_0 restricted to the LAT pair-opacity range (Gamma_min ~ 600).
priors_GRB260924A_onaxis_LATlf = {
    **{k: dict(v) for k, v in priors_GRB260924A_onaxis.items()},
    "loglf": {"low": 2.78, "high": 3.5},
}

# p >= 2.2 removes the low-p tail where eps_e compensates (p-2)/(p-1).
priors_GRB260924A_onaxis_p22 = {
    **{k: dict(v) for k, v in priors_GRB260924A_onaxis.items()},
    "p": {"low": 2.2, "high": 3.0},
}

priors_GRB260924A_onaxis_p22_LATlf = {
    **{k: dict(v) for k, v in priors_GRB260924A_onaxis_p22.items()},
    "loglf": {"low": 2.78, "high": 3.5},
}

# Power-law jet, pure ISM: s fixed at 4, no wind (A=0), no k_m.
# Matches the powerlaw_onaxis_p22 solution which piled at s~4 and k_m~0.
priors_GRB260924A_pl_ISM_s4 = {
    "loge0": {"low": 55.0, "high": 57.0},
    "logn0": {"low": -5.0, "high": 1.0},
    "logthc": {"low": -3.0, "high": -0.2},
    "logthv": {"low": -4.0, "high": -1.5},
    "p": {"low": 2.2, "high": 3.0},
    "s": {"low": 4.0, "high": 4.0},
    "loglf": {"low": 2.0, "high": 3.2},
    "A": {"low": 0.0, "high": 0.0},
    "logksi": {"low": -2.0, "high": 0.0},
    "A_V": {"low": 0.0, "high": 0.0},
    "logepsb": {"low": -5.0, "high": -1.0},
    "logepse": {"low": -2.5, "high": -0.4},
}

# Top-hat wind with logksi up to +1 (theta_v up to 10*theta_c) to test
# whether the data prefer the jet-edge viewing angle or go off-axis.
priors_GRB260924A_tophat_xi1 = {
    **{k: dict(v) for k, v in priors_GRB260924A_onaxis_p22.items()},
    "logksi": {"low": -2.0, "high": 1.0},
}

# Paper TH-Wind with theta_c fixed at 2 deg (log10 of radians).
priors_GRB260924A_tophat_xi1_thc2deg = {
    **{k: dict(v) for k, v in priors_GRB260924A_tophat_xi1.items()},
    "logthc": {"low": -1.4570926367, "high": -1.4570926367},
}

# Same paper TH-Wind priors, but raise the eps_B ceiling:
# log10(eps_B) in [-5, -0.4] instead of [-5, -1].
priors_GRB260924A_tophat_xi1_epsb04 = {
    **{k: dict(v) for k, v in priors_GRB260924A_tophat_xi1.items()},
    "logepsb": {"low": -5.0, "high": -0.4},
}

# Paper models with log10(eps_B) upper limit raised to -0.2 (lower bound unchanged).
priors_GRB260924A_tophat_xi1_epsb02 = {
    **{k: dict(v) for k, v in priors_GRB260924A_tophat_xi1.items()},
    "logepsb": {"low": -5.0, "high": -0.2},
}

# New paper TH-Wind (eps_B to -0.2) with theta_c fixed at 2 deg.
priors_GRB260924A_tophat_xi1_epsb02_thc2deg = {
    **{k: dict(v) for k, v in priors_GRB260924A_tophat_xi1_epsb02.items()},
    "logthc": {"low": -1.4570926367, "high": -1.4570926367},
}

# Top-hat + pure ISM, same viewing prior as tophat_xi1 (logksi to +1) so
# TH-Wind vs TH-ISM isolates the medium.
priors_GRB260924A_tophat_ISM_xi1 = {
    **{k: dict(v) for k, v in priors_GRB260924A_pl_ISM_s4.items()},
    "s": {"low": 0.0, "high": 0.0},
    "logksi": {"low": -2.0, "high": 1.0},
}

# Gaussian + pure ISM; logksi to +1 matches the top-hat viewing prior
# for equal-prior model comparison.
priors_GRB260924A_gaussian_ISM = {
    **{k: dict(v) for k, v in priors_GRB260924A_pl_ISM_s4.items()},
    "s": {"low": 0.0, "high": 0.0},
    "logksi": {"low": -2.0, "high": 1.0},
}

# Power-law ISM s=4 with the same logksi prior as the top-hat / Gaussian runs.
priors_GRB260924A_pl_ISM_s4_xi1 = {
    **{k: dict(v) for k, v in priors_GRB260924A_pl_ISM_s4.items()},
    "logksi": {"low": -2.0, "high": 1.0},
}

# Same as pl_ISM_s4_xi1 but with a shallower structure index s=2 fixed.
priors_GRB260924A_pl_ISM_s2_xi1 = {
    **{k: dict(v) for k, v in priors_GRB260924A_pl_ISM_s4_xi1.items()},
    "s": {"low": 2.0, "high": 2.0},
}

# Power-law ISM with free structure index s (same viewing/medium priors).
priors_GRB260924A_pl_ISM_sfree_xi1 = {
    **{k: dict(v) for k, v in priors_GRB260924A_pl_ISM_s4_xi1.items()},
    "s": {"low": 1.0, "high": 8.0},
}

# Same free-s PL--ISM prior, but cap the structure index at s=5.
priors_GRB260924A_pl_ISM_smax5_xi1 = {
    **{k: dict(v) for k, v in priors_GRB260924A_pl_ISM_sfree_xi1.items()},
    "s": {"low": 1.0, "high": 5.0},
}

priors_GRB260924A_pl_ISM_sfree_xi1_epsb02 = {
    **{k: dict(v) for k, v in priors_GRB260924A_pl_ISM_sfree_xi1.items()},
    "logepsb": {"low": -5.0, "high": -0.2},
}

# New paper PL--ISM (eps_B to -0.2) with the structure index capped at s=5.
priors_GRB260924A_pl_ISM_smax5_epsb02 = {
    **{k: dict(v) for k, v in priors_GRB260924A_pl_ISM_sfree_xi1_epsb02.items()},
    "s": {"low": 1.0, "high": 5.0},
}

# Power-law wind: paper PL--ISM priors, with n0=0 and the TH--Wind
# logA and k_m ranges.
priors_GRB260924A_pl_Wind_smax5_epsb02 = {
    **{k: dict(v) for k, v in priors_GRB260924A_pl_ISM_smax5_epsb02.items()},
}
priors_GRB260924A_pl_Wind_smax5_epsb02.pop("logn0", None)
priors_GRB260924A_pl_Wind_smax5_epsb02.pop("A", None)
priors_GRB260924A_pl_Wind_smax5_epsb02["n0"] = {"low": 0.0, "high": 0.0}
priors_GRB260924A_pl_Wind_smax5_epsb02["logA"] = {"low": -4.0, "high": 1.0}
priors_GRB260924A_pl_Wind_smax5_epsb02["k_m"] = {"low": 0.0, "high": 2.2}

# Same PL--Wind prior, with the electron index opened down to p=2.01.
priors_GRB260924A_pl_Wind_smax5_epsb02_p201 = {
    **{k: dict(v) for k, v in priors_GRB260924A_pl_Wind_smax5_epsb02.items()},
    "p": {"low": 2.01, "high": 3.0},
}

priors_GRB260924A_tophat_ISM_xi1_epsb02 = {
    **{k: dict(v) for k, v in priors_GRB260924A_tophat_ISM_xi1.items()},
    "logepsb": {"low": -5.0, "high": -0.2},
}

priors_GRB260924A_gaussian_ISM_epsb02 = {
    **{k: dict(v) for k, v in priors_GRB260924A_gaussian_ISM.items()},
    "logepsb": {"low": -5.0, "high": -0.2},
}


priors_GRB260924A_fixe1 = {
    # Isotropic equivalent energy [erg] — wide range to accommodate various energies
    "loge0": {"low": 55.0, "high": 57.0},
    # ISM number density [cm^-3]. Set to 0 for pure wind.
    "n0": {"low": 0.0, "high": 0.0},
    # Half-opening angle of jet core [rad]
    "logthc": {"low": -2.5, "high": -0.2},
    # Viewing angle [rad]
    "logthv": {"low": -4, "high": -1.5},  # On-axis: thv << thc
    # "logksi": {"low": -2.0, "high": -0.04},
    # Electron spectral index
    "p": {"low": 2.4, "high": 3.0},
    # Jet structure power-law index
    "s": {"low": 1, "high": 6},
    # log initial Lorentz factor
    "loglf": {"low": 2, "high": 3.2},  # Γ₀ ~ 10–10,000
    # Wind-like medium parameter
    "logA": {"low": -2.0, "high": 1},  # Wind medium strongly motivated
    "k_m": {"low": 0, "high": 2.0},
    "A_V": {"low": 0.0, "high": 2.0},
    # Magnetic field equipartition fraction
    "logepsb": {"low": -5, "high": -1},
    # Electron equipartition fraction
    "logepse": {"low": -1.0, "high": -1.0},
}

priors_GRB260924A_fixe2 = {
    # Isotropic equivalent energy [erg] — wide range to accommodate various energies
    "loge0": {"low": 55.0, "high": 57.0},
    # ISM number density [cm^-3]. Set to 0 for pure wind.
    "n0": {"low": 0.0, "high": 0.0},
    # Half-opening angle of jet core [rad]
    "logthc": {"low": -2.5, "high": -0.2},
    # Viewing angle [rad]
    "logthv": {"low": -4, "high": -1.5},  # On-axis: thv << thc
    # "logksi": {"low": -2.0, "high": -0.04},
    # Electron spectral index
    "p": {"low": 2.4, "high": 3.0},
    # Jet structure power-law index
    "s": {"low": 1, "high": 6},
    # log initial Lorentz factor
    "loglf": {"low": 2, "high": 3.2},  # Γ₀ ~ 10–10,000
    # Wind-like medium parameter
    "logA": {"low": -2.0, "high": 1},  # Wind medium strongly motivated
    "k_m": {"low": 0, "high": 2.0},
    "A_V": {"low": 0.0, "high": 2.0},
    # Magnetic field equipartition fraction
    "logepsb": {"low": -5, "high": -1},
    # Electron equipartition fraction
    "logepse": {"low": -0.699, "high": -0.699},
}

priors_GRB260924A_wind = {
    # Isotropic equivalent energy [erg] — wide range to accommodate various energies
    "loge0": {"low": 55.0, "high": 57.0},
    # Magnetic field equipartition fraction
    "logepsb": {"low": -6, "high": -1},
    # Electron equipartition fraction
    "logepse": {"low": -2.5, "high": -0.3},
    # ISM number density [cm^-3]. Set to 0 for pure wind.
    "n0": {"low": 0.0, "high": 0.0},
    # Half-opening angle of jet core [rad]
    "logthc": {"low": -3.5, "high": -0.2},
    # Viewing angle [rad]
    "logthv": {"low": -2.5, "high": -1.0},  # On-axis: thv << thc
    # Electron spectral index
    "p": {"low": 2.01, "high": 3.2},
    # Jet structure power-law index
    "s": {"low": 1, "high": 6},
    # log initial Lorentz factor
    "loglf": {"low": 1, "high": 4.0},  # Γ₀ ~ 10–10,000
    # Wind-like medium parameter
    "logA": {"low": -3.0, "high": 0.5},  # Wind medium strongly motivated
    "k_m": {"low": 0.0, "high": 2.5},
}

priors_GRB260924A_wind_perfonax = {
    # Isotropic equivalent energy [erg] — wide range to accommodate various energies
    "loge0": {"low": 55.0, "high": 57.0},
    # Magnetic field equipartition fraction
    "logepsb": {"low": -6, "high": -1},
    # Electron equipartition fraction
    "logepse": {"low": -2.5, "high": -0.3},
    # ISM number density [cm^-3]. Set to 0 for pure wind.
    "n0": {"low": 0.0, "high": 0.0},
    # Half-opening angle of jet core [rad]
    "logthc": {"low": -3.5, "high": -0.2},
    # Viewing angle [rad]
    "thv": {"low": 0.0, "high": 0.0},  # ~0.003–3 rad
    # Electron spectral index
    "p": {"low": 2.01, "high": 3.2},
    # Jet structure power-law index
    "s": {"low": 1, "high": 6},
    # log initial Lorentz factor
    "loglf": {"low": 1, "high": 4.0},  # Γ₀ ~ 10–10,000
    # Wind-like medium parameter
    "logA": {"low": -3.0, "high": 0.5},  # Wind medium strongly motivated
    "k_m": {"low": 0.0, "high": 2.0},
}

priors_GRB260924A_purewind_perfonax = {
    # Isotropic equivalent energy [erg] — wide range to accommodate various energies
    "loge0": {"low": 55.0, "high": 57.0},
    # Magnetic field equipartition fraction
    "logepsb": {"low": -6, "high": -1},
    # Electron equipartition fraction
    "logepse": {"low": -2.5, "high": -0.3},
    # ISM number density [cm^-3]. Set to 0 for pure wind.
    "n0": {"low": 0.0, "high": 0.0},
    # Half-opening angle of jet core [rad]
    "logthc": {"low": -3.5, "high": -0.2},
    # Viewing angle [rad]
    "thv": {"low": 0.0, "high": 0.0},  # ~0.003–3 rad
    # Electron spectral index
    "p": {"low": 2.01, "high": 3.2},
    # Jet structure power-law index
    "s": {"low": 1, "high": 6},
    # log initial Lorentz factor
    "loglf": {"low": 2, "high": 3.3},  # Γ₀ ~ 10–10,000
    # Wind-like medium parameter
    "logA": {"low": -3.0, "high": 0.5},  # Wind medium strongly motivated
    "k_m": {"low": 2.0, "high": 2.0},
}
priors_GRB260924A_wind_fixk = {
    # Isotropic equivalent energy [erg] — wide range to accommodate various energies
    "loge0": {"low": 55.0, "high": 57.0},
    # Magnetic field equipartition fraction
    "logepsb": {"low": -6, "high": -1},
    # Electron equipartition fraction
    "logepse": {"low": -2.5, "high": -0.3},
    # ISM number density [cm^-3]. Set to 0 for pure wind.
    "n0": {"low": 0.0, "high": 0.0},
    # Half-opening angle of jet core [rad]
    "logthc": {"low": -3.5, "high": -0.2},
    # Viewing angle [rad]
    "logthv": {"low": -5.0, "high": -0.2},  # ~0.003–3 rad
    # Electron spectral index
    "p": {"low": 2.01, "high": 3.2},
    # Jet structure power-law index
    "s": {"low": 6, "high": 6},
    # log initial Lorentz factor
    "loglf": {"low": 1, "high": 4.0},  # Γ₀ ~ 10–10,000
    # Wind-like medium parameter
    "logA": {"low": -3.0, "high": 0.5},  # Wind medium strongly motivated
    "k_m": {"low": 0.67, "high": 0.67},
}

priors_GRB260924A_wind_fixe = {
    # Isotropic equivalent energy [erg] — wide range to accommodate various energies
    "loge0": {"low": 55.0, "high": 57.0},
    # Magnetic field equipartition fraction
    "logepsb": {"low": -6, "high": -1},
    # Electron equipartition fraction
    "logepse": {"low": -1.0, "high": -1.0},
    # ISM number density [cm^-3]. Set to 0 for pure wind.
    "n0": {"low": 0.0, "high": 0.0},
    # Half-opening angle of jet core [rad]
    "logthc": {"low": -3.5, "high": -0.2},
    # Viewing angle [rad]
    "logthv": {"low": -5.0, "high": -0.2},  # ~0.003–3 rad
    # Electron spectral index
    "p": {"low": 2.01, "high": 3.2},
    # Jet structure power-law index
    "s": {"low": 1.0, "high": 8.0},
    # log initial Lorentz factor
    "loglf": {"low": 1, "high": 4.0},  # Γ₀ ~ 10–10,000
    # Wind-like medium parameter
    "logA": {"low": -3.0, "high": 0.5},  # Wind medium strongly motivated
    "k_m": {"low": 1.0, "high": 3.0},
}

priors_GRB260924A_ism_plus_wind = {
    # Isotropic equivalent energy [erg] — wide range to accommodate various energies
    "loge0": {"low": 49, "high": 56},
    # Magnetic field equipartition fraction
    "logepsb": {"low": -6, "high": -1},
    # Electron equipartition fraction
    "logepse": {"low": -2.5, "high": -0.3},
    # ISM number density [cm^-3]
    "logn0": {"low": -3.0, "high": 1.0},
    # Half-opening angle of jet core [rad]
    "logthc": {"low": -1.824, "high": -1.296},
    # Viewing angle [rad]
    "logthv": {"low": -5.0, "high": 0.497},  # ~0.003–3 rad
    # Electron spectral index
    "p": {"low": 2.1, "high": 2.1},
    # Jet structure power-law index
    "s": {"low": 1, "high": 8},
    # log initial Lorentz factor
    "loglf": {"low": 1.0, "high": 4.0},  # Γ₀ ~ 10–10,000
    # Wind-like medium parameter
    "logA": {"low": -3.0, "high": 1.0},  # Wind medium strongly motivated
    "k_m": {"low": 1.0, "high": 3.0},
}

priors_ism_fixlf = {
    # Isotropic equivalent energy [erg] — wide range to accommodate various energies
    "loge0": {"low": 49, "high": 56},
    # Magnetic field equipartition fraction
    "logepsb": {"low": -6, "high": -1},
    # Electron equipartition fraction
    "logepse": {"low": -1.0, "high": -1.0},
    # ISM number density [cm^-3]
    "logn0": {"low": -3.0, "high": 1.0},
    # Half-opening angle of jet core [rad]
    "logthc": {"low": -2.5, "high": -0.2},  # ~0.003–0.6 rad
    # Viewing angle [rad]
    "logthv": {"low": -5.0, "high": 0.497},  # ~..–3 rad
    # Electron spectral index
    "p": {"low": 2.01, "high": 3.5},
    # Jet structure power-law index
    "s": {"low": 1, "high": 8},
    # log initial Lorentz factor
    "loglf": {"low": 3.0, "high": 3.0},  # Γ₀ ~ 1000
    # Wind-like medium parameter
    "logA": {"low": 0.0, "high": 0.0},
}

priors_ism_plus_wind_fixlf = {
    # Isotropic equivalent energy [erg] — wide range to accommodate various energies
    "loge0": {"low": 49, "high": 56},
    # Magnetic field equipartition fraction
    "logepsb": {"low": -6, "high": -1},
    # Electron equipartition fraction
    "logepse": {"low": -1, "high": -1},
    # ISM number density [cm^-3]
    "logn0": {"low": -3.0, "high": 1.0},
    # Half-opening angle of jet core [rad]
    "logthc": {"low": -2.5, "high": -0.2},  # ~0.003–0.6 rad
    # Viewing angle [rad]
    "logthv": {"low": -5.0, "high": 0.497},  # ~..–3 rad
    # Electron spectral index
    "p": {"low": 2.01, "high": 3.5},
    # Jet structure power-law index
    "s": {"low": 1, "high": 8},
    # log initial Lorentz factor
    "loglf": {"low": 2.0, "high": 2.0},  # Γ₀ ~ 100
    # Wind-like medium parameter
    "logA": {"low": -10.0, "high": 10.0},  # Wind medium strongly motivated
    "k_m": {"low": 1.0, "high": 3.0},
}

priors_wind_fixlf = {
    # Isotropic equivalent energy [erg] — wide range to accommodate various energies
    "loge0": {"low": 49, "high": 58},
    # Magnetic field equipartition fraction
    "logepsb": {"low": -6, "high": -1},
    # Electron equipartition fraction
    "logepse": {"low": -2.5, "high": -0.3},
    # ISM number density [cm^-3]. Set to 0 for pure wind.
    "n0": {"low": 0.0, "high": 0.0},
    # Half-opening angle of jet core [rad]
    "logthc": {"low": -1.76, "high": -0.2},  # ~0.003–0.6 rad
    # Viewing angle [rad]
    "logthv": {"low": -5.0, "high": 0.497},  # ~0.003–3 rad
    # Electron spectral index
    "p": {"low": 2.01, "high": 3.5},
    # Jet structure power-law index
    "s": {"low": 1, "high": 8},
    # log initial Lorentz factor
    "loglf": {"low": 3.0, "high": 3.0},  # Γ₀ ~ 1000
    # Wind-like medium parameter
    "logA": {"low": -10.0, "high": 10.0},  # Wind medium strongly motivated
    # Wind density slope, n ∝ r^{-k_m}
    "k_m": {"low": 1.0, "high": 3.0},
}

# Map of available priors sets
priors_map = {
    "generic": priors_generic,
    "onax": priors_onax,
    "dirty_fireball": priors_dirty_fireball,
    "sgrb": priors_sgrb,
    "ulgrb": priors_ulgrb,
    "collapsar": priors_collapsar,
    "llgrb": priors_llgrb,
    "structured_offaxis": priors_structured_offaxis,
    "tophat": priors_tophat,
    "230812B": priors_230812B,
    "230812B_ism_spec": priors_230812B_ism_spec,
    "230812B_wind_spec": priors_230812B_wind_spec,
    "230812B_wind": priors_230812B_wind_jetsimpy,
    "230812B_wind_vegas": priors_230812B_wind_vegas,
    "250916A": priors_250916A,
    "250916A_perfonax": priors_250916A_perfonax,
    "250916A_Gamma": priors_250916A_Gamma,
    "250916A_onax": priors_250916A_onax,
    "250916A_offax": priors_250916A_offax,
    "250916A_offax1": priors_250916A_offax1,
    "250916A_onax_gam3": priors_250916A_onax_gam3,
    "250916A_offax_gam3": priors_250916A_offax_gam3,
    "250916A_onax_gam2": priors_250916A_onax_gam2,
    "250916A_offax_gam2": priors_250916A_offax_gam2,
    "250916A_onax_gam10": priors_250916A_onax_gam10,
    "250916A_offax_gam10": priors_250916A_offax_gam10,
    "250916A_onax_ksi": priors_250916A_onax_ksi,
    "250916A_offax_ksi": priors_250916A_offax_ksi,
    "250916A_gam2": priors_250916A_gam2,
    "250916A_gam3": priors_250916A_gam3,
    "250916A_gam5": priors_250916A_gam5,
    # "260924A": priors_260924A,
    "generic_highb": priors_generic_highb,
    "generic_wind": priors_generic_wind,
    "generic_wind_fixe": priors_generic_wind_fixe,
    "generic_ism_plus_wind": priors_generic_ism_plus_wind,
    "GRB260924A_wind": priors_GRB260924A_wind,
    "GRB260924A_wind_perfonax": priors_GRB260924A_wind_perfonax,
    "GRB260924A_purewind_perfonax": priors_GRB260924A_purewind_perfonax,
    "GRB260924A_wind_fixe": priors_GRB260924A_wind_fixe,
    "GRB260924A_wind_fixk": priors_GRB260924A_wind_fixk,
    "GRB260924A_ism": priors_GRB260924A_ism,
    "GRB260924A_ism_plus_wind": priors_GRB260924A_ism_plus_wind,
    "GRB260924A": priors_GRB260924A,
    "GRB260924A_fixe1": priors_GRB260924A_fixe1,
    "GRB260924A_fixe2": priors_GRB260924A_fixe2,
    "GRB260924A_hostext": priors_GRB260924A_hostext,
    "GRB260924A_hostext_nohost": priors_GRB260924A_hostext_nohost,
    "GRB260924A_nohost_wide": priors_GRB260924A_nohost_wide,
    "GRB260924A_nohost_wide_LATlf": priors_GRB260924A_nohost_wide_LATlf,
    "GRB260924A_nohost_wide_p28": priors_GRB260924A_nohost_wide_p28,
    "GRB260924A_nohost_wide_p26": priors_GRB260924A_nohost_wide_p26,
    "GRB260924A_freeview": priors_GRB260924A_freeview,
    "GRB260924A_onaxis": priors_GRB260924A_onaxis,
    "GRB260924A_onaxis_LATlf": priors_GRB260924A_onaxis_LATlf,
    "GRB260924A_onaxis_p22": priors_GRB260924A_onaxis_p22,
    "GRB260924A_onaxis_p22_LATlf": priors_GRB260924A_onaxis_p22_LATlf,
    "GRB260924A_pl_ISM_s4": priors_GRB260924A_pl_ISM_s4,
    "GRB260924A_tophat_xi1": priors_GRB260924A_tophat_xi1,
    "GRB260924A_tophat_xi1_thc2deg": priors_GRB260924A_tophat_xi1_thc2deg,
    "GRB260924A_tophat_xi1_epsb04": priors_GRB260924A_tophat_xi1_epsb04,
    "GRB260924A_tophat_xi1_epsb02": priors_GRB260924A_tophat_xi1_epsb02,
    "GRB260924A_tophat_xi1_epsb02_thc2deg": priors_GRB260924A_tophat_xi1_epsb02_thc2deg,
    "GRB260924A_tophat_ISM_xi1": priors_GRB260924A_tophat_ISM_xi1,
    "GRB260924A_gaussian_ISM": priors_GRB260924A_gaussian_ISM,
    "GRB260924A_pl_ISM_s4_xi1": priors_GRB260924A_pl_ISM_s4_xi1,
    "GRB260924A_pl_ISM_s2_xi1": priors_GRB260924A_pl_ISM_s2_xi1,
    "GRB260924A_pl_ISM_sfree_xi1": priors_GRB260924A_pl_ISM_sfree_xi1,
    "GRB260924A_pl_ISM_smax5_xi1": priors_GRB260924A_pl_ISM_smax5_xi1,
    "GRB260924A_pl_ISM_sfree_xi1_epsb02": priors_GRB260924A_pl_ISM_sfree_xi1_epsb02,
    "GRB260924A_pl_ISM_smax5_epsb02": priors_GRB260924A_pl_ISM_smax5_epsb02,
    "GRB260924A_pl_Wind_smax5_epsb02": priors_GRB260924A_pl_Wind_smax5_epsb02,
    "GRB260924A_pl_Wind_smax5_epsb02_p201": priors_GRB260924A_pl_Wind_smax5_epsb02_p201,
    "GRB260924A_tophat_ISM_xi1_epsb02": priors_GRB260924A_tophat_ISM_xi1_epsb02,
    "GRB260924A_gaussian_ISM_epsb02": priors_GRB260924A_gaussian_ISM_epsb02,
    "ism_plus_wind_fixlf": priors_ism_plus_wind_fixlf,
    "wind_fixlf": priors_wind_fixlf,
    "ism_fixlf": priors_ism_fixlf,
}

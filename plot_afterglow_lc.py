#!/usr/bin/env python
"""Plot afterglow light curves from a JSON config (jet params + options).

The config is the file MultiNest writes at the end of a run
(``lc_plot_config.json``), or any hand-edited file with the same schema.

Example
-------
  python plot_afterglow_lc.py --config output/.../lc_plot_config.json

  python plot_afterglow_lc.py --config my_params.json --outdir plots/tmp \\
      --obsfile data/GRB260924A/GRB260924A_full_corr_1keV.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any, Mapping, MutableMapping, Optional

import numpy as np

from afterglow_model import (
    compute_plot_data,
    set_afterglow_library,
)
from afterglow_plot import lc_plot
from lc_plot_settings import lc_plot_settings_default, lc_plot_settings_map

logger = logging.getLogger(__name__)

LC_PLOT_CONFIG_FILENAME = "lc_plot_config.json"


def _jsonable(value: Any) -> Any:
    """Convert numpy scalars / arrays to plain JSON types."""
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def build_lc_plot_config(
    params: Mapping[str, Any],
    obsfile: str,
    *,
    library: str = "vegas",
    outdir: str = "",
    lc_plot_settings: str = "default",
    name_suffix: str = "",
    hide_z_text: bool = False,
    save_plot: bool = True,
    show_plot: bool = False,
    n_traces: int = 0,
    meta: Optional[Mapping[str, Any]] = None,
) -> dict:
    """Assemble a JSON-serialisable light-curve plot config.

    ``params`` must be ready for :func:`afterglow_model.compute_plot_data`
    (e.g. ``logthv`` already set if the fit used ``ξ``, flags as 0/1 ints).
    """
    config = {
        "obsfile": obsfile,
        "library": library,
        "lc_plot_settings": lc_plot_settings,
        "params": _jsonable(dict(params)),
        "plot": {
            "outdir": outdir,
            "name_suffix": name_suffix,
            "hide_z_text": bool(hide_z_text),
            "save_plot": bool(save_plot),
            "show_plot": bool(show_plot),
            "n_traces": int(n_traces),
        },
    }
    if meta:
        config["meta"] = _jsonable(dict(meta))
    return config


def write_lc_plot_config(path: str, config: Mapping[str, Any]) -> str:
    """Write ``config`` to ``path`` (JSON, indented). Returns ``path``."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_jsonable(config), handle, indent=2, sort_keys=True)
        handle.write("\n")
    return path


def load_lc_plot_config(path: str) -> dict:
    """Load a light-curve plot config from JSON."""
    with open(path, encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"config root must be an object: {path}")
    if "params" not in config or "obsfile" not in config:
        raise ValueError(f"config must contain 'params' and 'obsfile': {path}")
    return config


def _resolve_plot_settings(name_or_dict) -> dict:
    if isinstance(name_or_dict, Mapping):
        return dict(name_or_dict)
    if not name_or_dict:
        return lc_plot_settings_default
    settings = lc_plot_settings_map.get(str(name_or_dict))
    if settings is None:
        raise ValueError(
            f"unknown lc_plot_settings {name_or_dict!r}; "
            f"choose one of {sorted(lc_plot_settings_map)}"
        )
    return settings


def plot_from_config(
    config: Mapping[str, Any],
    *,
    obsfile: Optional[str] = None,
    outdir: Optional[str] = None,
    name_suffix: Optional[str] = None,
) -> str:
    """Evaluate the model and draw the light-curve plot described by ``config``.

    Optional kwargs override the corresponding config fields. Returns the
    output directory used for the figure.
    """
    params = dict(config["params"])
    obs = obsfile or config["obsfile"]
    library = config.get("library", "vegas")
    plot_opts = dict(config.get("plot") or {})
    basedir = outdir if outdir is not None else plot_opts.get("outdir") or "."
    suffix = (
        name_suffix
        if name_suffix is not None
        else plot_opts.get("name_suffix", "")
    )
    hide_z_text = bool(plot_opts.get("hide_z_text", False))
    save_plot = bool(plot_opts.get("save_plot", True))
    show_plot = bool(plot_opts.get("show_plot", False))
    settings = _resolve_plot_settings(config.get("lc_plot_settings", "default"))

    os.makedirs(basedir, exist_ok=True)
    set_afterglow_library(library)

    logger.info(
        "plot_afterglow_lc: library=%s obsfile=%s outdir=%s jetType=%s",
        library,
        obs,
        basedir,
        params.get("jetType"),
    )
    # Median-only by default; posterior ribbons need precomputed sample params.
    plot_data = compute_plot_data(
        params,
        [],
        obs,
        settings["xlim"],
        library=library,
    )
    lc_plot(
        basedir,
        plot_data,
        show_plot=show_plot,
        save_plot=save_plot,
        hide_z_text=hide_z_text,
        plot_settings=settings,
        name_suffix=suffix,
    )
    return basedir


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Plot afterglow light curves from a JSON config of jet parameters "
            "and options (as dumped by MultiNest)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Example:\n"
            "  python plot_afterglow_lc.py "
            "--config output/.../lc_plot_config.json\n"
        ),
    )
    parser.add_argument(
        "--config",
        required=True,
        help=f"path to {LC_PLOT_CONFIG_FILENAME} (or compatible JSON)",
    )
    parser.add_argument(
        "--obsfile",
        default=None,
        help="override observations CSV from the config",
    )
    parser.add_argument(
        "--outdir",
        default=None,
        help="override output directory for the figure",
    )
    parser.add_argument(
        "--name-suffix",
        default=None,
        help="override figure name suffix (e.g. bestfit)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="display the figure interactively",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    config = load_lc_plot_config(args.config)
    if args.show:
        config.setdefault("plot", {})
        config["plot"]["show_plot"] = True

    basedir = plot_from_config(
        config,
        obsfile=args.obsfile,
        outdir=args.outdir,
        name_suffix=args.name_suffix,
    )
    logger.info("Light-curve plot written under %s", basedir)
    return 0


if __name__ == "__main__":
    sys.exit(main())

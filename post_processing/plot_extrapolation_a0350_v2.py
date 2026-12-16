r"""
    V2 of the A0.35 extrapolation figure (the appendix's fig:model_freq_a035_ext) with the
    third arrow: the identified range in between the dashed lines is marked as
    "interpolation" at the same height as the two "extrapolation" arrows. The deployed v1
    (two extrapolation arrows only) stays in place.
"""
import sys
import numpy as np
from os import makedirs
from os.path import join, dirname, abspath

ROOT = dirname(dirname(abspath(__file__)))
MODEL_DIR = join(ROOT, "modeling_synchronization")
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

import analyze_synchronization_stuart_landau_extended as ext

SAVE_PNG = join(ext.FIG_DIR_PADDLED, "extrapolation",
                "frequency_sweep_extrapolation_A0.350_no_lines_v2.png")


def main() -> None:
    makedirs(dirname(SAVE_PNG), exist_ok=True)
    d = np.load(join(ext.DATA_DIR, "spectra_model_resonant_balance_A0.350_scaled.npz"))
    ext.plot_extrapolation_waterfall(np.asarray(d["f_p"], dtype=float),
                                     np.asarray(d["f_cl"], dtype=float),
                                     np.asarray(d["a_cl_extended"], dtype=float),
                                     SAVE_PNG, overlay=False, interpolation_arrow=True)
    print(f"saved {SAVE_PNG} (+pdf)")


if __name__ == "__main__":
    main()

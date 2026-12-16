"""
    Data and FFT loaders of the post-processing scripts. The three functions duplicate
    their model-side counterparts in ``modeling_synchronization/utils.py`` (owner decision
    D1: two independent utils, no shared definitions) and stay here until their last
    plotting consumer migrates to the model-side import; then they are removed.

    The shared script-interface helpers (root resolution, the deployed-write guard, the
    coefficients-CSV resolution) live in ``script_interface.py`` because the plain module
    name ``utils`` is ambiguous between the two script directories once the rung-3 module
    has been imported.
"""
import numpy as np
import pandas as pd

from glob import glob
from os.path import join
from scipy.signal import welch
from typing import Tuple, Union
from scipy.interpolate import interp1d


def load_force_coeffs(load_path, usecols=[0, 1, 4], names=["t", "cx", "cy"]) -> pd.DataFrame:
    dirs = sorted(glob(join(load_path, "postProcessing", "forces", "*")), key=lambda x: float(x.split("/")[-1]))
    coeffs = [pd.read_csv(join(p, "coefficient.dat"), sep=r"\s+", comment="#", header=None, usecols=usecols, names=names)
              for p in dirs]
    if len(coeffs) == 1:
        coeffs = coeffs[0]
    else:
        coeffs = pd.concat(coeffs)

    # remove duplicates (resulting from dt < write precision) and reset the idx
    coeffs.drop_duplicates(["t"], inplace=True)
    coeffs.reset_index(inplace=True, drop=True)
    return coeffs


def compute_fft(data: np.ndarray, dt: Union[float, int], nfft: Union[int, None] = None, zero_padding: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    # add some zero-padding
    _f, _a = welch(data, 1/dt, nperseg=len(data), nfft=nfft if nfft is not None else zero_padding * len(data), window="boxcar")
    return _f, _a


def interpolate_uniform(t: np.ndarray, data: np.ndarray, dt: Union[float, int]=1e-6):
    # get start and end time
    t_start, t_end = t[0], t[-1]

    # use standard interpolation to get values at const. dt
    _interpolator = interp1d(t, data, fill_value="extrapolate")
    # dt = float("{:.1e}".format(t[-1] - t[-2]))

    t_new = np.arange(start=t_start + dt, stop=t_end, step=dt)
    return t_new, _interpolator(t_new)


if __name__ == "__main__":
    pass

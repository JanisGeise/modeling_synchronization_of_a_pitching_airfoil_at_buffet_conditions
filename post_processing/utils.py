"""
    Data, FFT and surface-field loaders of the post-processing scripts. The module is
    independent of ``modeling_synchronization/utils.py`` (two separate utils modules, no
    shared function definitions).

    The shared script-interface helpers (root resolution, the deployed-write guard, the
    coefficients-CSV resolution) live in ``script_interface.py`` because the plain module
    name ``utils`` is ambiguous between the two script directories.
"""
import numpy as np
import pandas as pd
import torch as pt

from glob import glob
from os.path import join
from scipy.signal import welch
from typing import Tuple, Union
from scipy.interpolate import interp1d
from flowtorch.data import CSVDataloader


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


def compute_camber_line(x_coordinates, c: float = 0.15, xf_max: float = 0.5, f_max: float = 0.005):
    # use parabolic spline to compute camber line
    x_coordinates /= c
    # a = 1 / xf^2 * f_max
    a = 1 / pow(xf_max, 2) * f_max
    # (1 - 2 * xf) / xf^2
    b = (1 - 2 * xf_max) / pow(xf_max, 2)
    # y = a * (x * (1 - x) / (1 + b * x))
    _camber = a * (x_coordinates * (1 - x_coordinates) / (1 + b * x_coordinates))
    x_coordinates *= c
    return x_coordinates, _camber


def load_surface_data(load_path: str, field: str, xy: bool,
                      t_start: Union[float, int], t_end: Union[float, int] = 1) -> Tuple[pt.Tensor, pt.Tensor, pt.Tensor, pt.Tensor, pt.Tensor, int, list]:
    # instantiate loader
    loader = CSVDataloader.from_foam_surface(join(load_path, "postProcessing", "surface"), f"{field}_airfoil.raw")

    # new mesh is oriented in the x-y-plane or in the x-z-plane depending on the setup
    if xy:
        xz = loader.vertices[:, [0, 1]]
    else:
        xz = loader.vertices[:, [0, 2]]

    # take all times starting at t = XX to compute the mean cp if we have URANS. If the last time < t_start just use the last few
    write_times = [t for t in loader.write_times if t_start <= float(t) <= t_end]
    if not write_times:
        write_times = loader.write_times[-100:]

    # for URANS we want to avg. therefore we have to adjust write_times
    cp_temp = loader.load_snapshot(f"{field}_x" if field == "wallShearStress" else field, write_times).unsqueeze(-1)

    # average in spanwise direction
    xz_unique, inverse = pt.unique(xz, dim=0, return_inverse=True)
    cp_avg = pt.zeros((xz_unique.shape[0], *cp_temp.shape[1:]))

    for j in range(xz_unique.shape[0]):
        cp_avg[j] = cp_temp[inverse == j].mean(dim=0)

    x_temp = xz_unique[:, 0]
    z_temp = xz_unique[:, 1]
    cp_temp = cp_avg

    # compute the camber line for dividing into PS / SS
    x_camber_temp, camber_line = compute_camber_line(x_temp, c=1, xf_max=0.5, f_max=0.05)

    # get all coordinates for suction and pressure side
    is_suction = z_temp > camber_line
    is_pressure = ~is_suction

    cp_suction = cp_temp[is_suction]
    cp_pressure = cp_temp[is_pressure]

    x_suction = x_temp[is_suction]
    z_suction = z_temp[is_suction]
    x_pressure = x_temp[is_pressure]
    z_pressure = z_temp[is_pressure]

    idx_suction = pt.argsort(x_suction, descending=True)
    x_suction = x_suction[idx_suction]
    z_suction = z_suction[idx_suction]
    cp_suction = cp_suction[idx_suction]

    idx_pressure = pt.argsort(x_pressure)
    x_pressure = x_pressure[idx_pressure]
    z_pressure = z_pressure[idx_pressure]
    cp_pressure = cp_pressure[idx_pressure]

    x_sorted = pt.cat([x_suction, x_pressure])
    z_sorted = pt.cat([z_suction, z_pressure])
    cp_sorted = pt.cat([cp_suction, cp_pressure])

    return x_sorted, z_sorted, cp_sorted, camber_line, x_camber_temp, len(x_suction), write_times


if __name__ == "__main__":
    pass

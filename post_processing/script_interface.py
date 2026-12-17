"""
    Shared script interface of the post-processing scripts: the root resolution with the
    environment fallbacks, the deployed-write guard, the coefficients-CSV resolution and
    the coefficients loader.

    This module exists under its own name because the plain module name ``utils`` is
    ambiguous between the two script directories: once the rung-3 model module is
    imported, ``sys.modules`` caches the model-side ``utils``, so the plotting scripts
    must import their shared helpers from a module whose name does not collide.
"""
import logging
import sys

from csv import DictReader
from os import environ
from os.path import abspath, dirname, exists, join

# the shared constants live at the repository root; make it importable for every consumer
# that imports this module directly
ROOT = dirname(dirname(abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from constants import (COEFF_CSV_SUBPATH, DEFAULT_DATA_ROOT, DEFAULT_PLOTS_DIR,
                       UNPITCHED_SUBPATH)

logger = logging.getLogger(__name__)

# re-exported for the plotting scripts: the deployed plots tree is the default output root
DEPLOYED_PLOTS_ROOT = DEFAULT_PLOTS_DIR


def resolve_root(cli_value, env_key: str, default: str):
    """
    Resolve one root from the CLI, the environment or the default.

    :param cli_value: the explicit CLI value, or None to fall back
    :type cli_value: str | None
    :param env_key: the environment fallback key
    :type env_key: str
    :param default: the default root that reproduces the deployed tree
    :type default: str
    :return: the absolute root and whether it was redirected away from the default
    :rtype: tuple[str, bool]
    """
    if cli_value is not None:
        return abspath(cli_value), True
    env_value = environ.get(env_key)
    if env_value:
        return abspath(env_value), True
    return default, False


def check_output_guard(output_root: str, redirected: bool) -> None:
    """
    Refuse a redirected run whose output root lies under a deployed tree (the plots tree or
    the data tree): the deployed outputs are the immovable baseline of the equivalence
    comparisons, so a redirected run must never write into them.

    :param output_root: the resolved output root
    :type output_root: str
    :param redirected: whether the output root was explicitly redirected
    :type redirected: bool
    :return: None
    :rtype: None
    """
    if not redirected:
        return
    candidate = abspath(output_root)
    for deployed in (abspath(DEPLOYED_PLOTS_ROOT), abspath(DEFAULT_DATA_ROOT)):
        if candidate == deployed or candidate.startswith(deployed + "/"):
            logger.error("the redirected output root %s lies under the deployed %s; refused",
                         candidate, deployed)
            raise SystemExit(1)


def resolve_coefficients_csv(output_root: str, redirected: bool) -> str:
    """
    Resolve the identified coefficients CSV.

    A redirected run prefers the copy under the redirected output root (the tables live
    next to the figures in the plots tree) and falls back to the deployed CSV with a
    warning.

    :param output_root: the resolved output root
    :type output_root: str
    :param redirected: whether the output root was explicitly redirected
    :type redirected: bool
    :return: the path of the coefficients CSV to read
    :rtype: str
    """
    deployed_csv = join(DEPLOYED_PLOTS_ROOT, COEFF_CSV_SUBPATH)
    if not redirected:
        return deployed_csv
    redirected_csv = join(output_root, COEFF_CSV_SUBPATH)
    if exists(redirected_csv):
        return redirected_csv
    logger.warning("no coefficients CSV under the redirected output root; "
                   "falling back to the deployed %s", deployed_csv)
    return deployed_csv


def load_coefficients(coeff_csv: str) -> dict:
    """
    Read the identified coefficients CSV into a symbol-to-value mapping.

    :param coeff_csv: the path of the coefficients CSV
    :type coeff_csv: str
    :return: the identified coefficients keyed by their symbols
    :rtype: dict
    """
    with open(coeff_csv, newline="") as fh:
        return {row["symbol"]: float(row["value"]) for row in DictReader(fh)}


if __name__ == "__main__":
    pass

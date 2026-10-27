# relMT - Program to compute relative earthquake moment tensors
# Copyright (C) 2024 Wasja Bloch, Doriane Drolet, Michael Bostock
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along with
# this program. If not, see <http://www.gnu.org/licenses/>.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Naming conventions and configuration classes for relMT"""

import logging
import yaml
import inspect
import os
from relmt import default
from functools import wraps
from collections.abc import Generator, Callable
from typing import TypedDict
from pathlib import Path

from collections import namedtuple, defaultdict

_LEVEL_NAME_MAP = {
    "CRITICAL": logging.CRITICAL,
    "ERROR": logging.ERROR,
    "WARNING": logging.WARNING,
    "INFO": logging.INFO,
    "DEBUG": logging.DEBUG,
    "NOTSET": logging.NOTSET,
    None: logging.NOTSET,
}

_LOG_FORMAT = defaultdict(
    lambda: "{levelname:<8s}: {message}",
    {"DEBUG": "{levelname: <8s}: {asctime} {name}.{funcName}: {message}"},
)

_CURRENT_LOG_LEVEL_NAME = "INFO"
_CURRENT_LOG_LEVEL = _LEVEL_NAME_MAP[_CURRENT_LOG_LEVEL_NAME]
_REGISTERED_LOGGERS: set[str] = set()

logsh = logging.StreamHandler()
logsh.setLevel(_CURRENT_LOG_LEVEL)
logsh.setFormatter(logging.Formatter(_LOG_FORMAT[_CURRENT_LOG_LEVEL_NAME], style="{"))


def _resolve_log_level(level: str | int) -> tuple[int, str]:
    """Normalize log level input to (numeric, textual) representation.

    ..note: Written by gpt-5-codex
    """

    if isinstance(level, str):
        normalized = level.upper()
        if normalized not in _LEVEL_NAME_MAP:
            msg = (
                f"Unknown log level '{level}'. "
                f"Valid options are: {', '.join(sorted(_LEVEL_NAME_MAP))}."
            )
            raise ValueError(msg)
        return _LEVEL_NAME_MAP[normalized], normalized

    if isinstance(level, int):
        for name, value in _LEVEL_NAME_MAP.items():
            if level == value:
                return value, name
        msg = (
            f"Unknown numeric log level '{level}'. "
            f"Valid options are: {', '.join(sorted(_LEVEL_NAME_MAP))}."
        )
        raise ValueError(msg)

    raise TypeError(f"Log level must be 'str' or 'int', not: {type(level)!r}")


def set_loglevel(level: str | int) -> str:
    """Set the log level for the relMT package loggers.

    ..note: Written by gpt-5-codex
    """

    global _CURRENT_LOG_LEVEL, _CURRENT_LOG_LEVEL_NAME

    numeric_level, text_level = _resolve_log_level(level)
    _CURRENT_LOG_LEVEL = numeric_level
    _CURRENT_LOG_LEVEL_NAME = text_level

    logsh.setLevel(numeric_level)
    logsh.setFormatter(
        logging.Formatter(_LOG_FORMAT[_CURRENT_LOG_LEVEL_NAME], style="{")
    )

    for logger_name in _REGISTERED_LOGGERS.copy():
        logging.getLogger(logger_name).setLevel(numeric_level)

    return text_level


def register_logger(logger_or_name: str | logging.Logger) -> logging.Logger:
    """Attach the relMT handler and current log level to a logger.

    ..note: Written by gpt-5-codex
    """

    if isinstance(logger_or_name, logging.Logger):
        logger = logger_or_name
    else:
        logger = logging.getLogger(logger_or_name)

    if logsh not in logger.handlers:
        logger.addHandler(logsh)
        # Don't propagate to parent, so message only appears once.
        logger.propagate = False

    logger.setLevel(_CURRENT_LOG_LEVEL)
    _REGISTERED_LOGGERS.add(logger.name)

    return logger


register_logger("relmt")
logger = register_logger(__name__)

# Naming conventions for output files
# Files that are depend on cluster
basenames = {
    # Cluster
    "config": ("Central configuration file", "config.yaml"),
    "exclude": ("Excluded stations, events and phases", "exclude.yaml"),
    "event": (
        "Seismic event locations, magnitudes and names",
        "events.txt",
    ),
    "station": ("Station codes and locations", "stations.txt"),
    "phase": (
        "Seismic phase arrival times and take-off angles",
        "phases.txt",
    ),
    "reference_mt": (
        "Reference moment tensor elements",
        "reference_mt.txt",
    ),
    "relative_mt": (
        "Relative moment tensor elements",
        "relative_mt.txt",
    ),
    "mt_summary": (
        "Summary of moment tensor results",
        "mt_summary.txt",
    ),
    "bootstrap_mt": (
        "Relative moment tensors from bootstrap sub-sampling",
        "bootstrap_mts.txt",
    ),
    "bootstrap_statistics": (
        "Diagnostic values extracted from bootstrap statistics",
        "bootstrap_stats.txt",
    ),
    "amplitude_matrix": (
        "Left hand side of the linear system",
        "amplitude_matrix.npz",
    ),
    "amplitude_data_vector": (
        "Right hand side of the linear system",
        "amplitude_data_vector.npy",
    ),
    "amplitude_scale": (
        "Event scaling vector applied to linear system",
        "amplitude_scale.npy",
    ),
    "bandpass": (
        "Optimal filter pass bands per event per station",
        "bandpass.yaml",
    ),
}


# Files that are depend on cluster, phase
basenames_phase = {
    "amplitude_observation": (
        "Amplitude ratios and misfits for event pairs/triplets on a station",
        "amplitudes.txt",
    ),
    "amplitude_summary": (
        "Amplitude observation with posterior misfit measures",
        "amplitude_summary.txt",
    ),
}


# Files that are depend on cluster, station, phase
basenames_phase_station = {
    "waveform_array": ("Phase waveforms on one station", "wvarr.npy"),
    "waveform_header": (
        "Waveform meta data. Without station and phase argument: default-hdr.yaml",
        "hdr.yaml",
    ),
    "combination": (
        "Two column list of allowed event combinations.",
        "combinations.txt",
    ),
    "mccc_time_shift": (
        "Time shifts from Multi-channel cross correlation",
        "dt_cc.txt",
    ),
    "mccc_lag_times": (
        "Pair wise lag times from Multi-channel cross correlation",
        "lag_times.txt",
    ),
    "cc_matrix": ("Cross-correlation matrix", "cc.txt"),
    "cc_vector": ("Averaged cross-correlation vector", "c.txt"),
    "pca_time_shift": ("Time shifts from principal component analysis", "dt_pca.txt"),
    "pca_objective": ("Value of principal component objective function", "phi.txt"),
}


# Suffix to add to cleaned amplitude observations
clean_amplitude_suffix = "admit"
synthetic_amplitude_suffix = "-synthetic"


def combine_suffixes(*suffixes: str) -> str:
    """Combine multiple suffixes into one, with single leading '-' and no trailing '-'"""
    clean_suffixes = [s.lstrip("-") for s in suffixes if s]
    return "-".join(clean_suffixes)


def aligndir(iteration: int | None) -> str:
    """Return the name of the alignment directory for a given iteration"""
    if iteration is None or iteration == 0:
        return Path("data")
    elif iteration > 0:
        return Path(f"align{iteration}")
    else:
        msg = f"'n_align' must be >= 0, not: '{iteration}'.\n"
        raise ValueError(msg)


def file(
    file_id: str,
    station: str = "",
    phase: str = "",
    n_align: int | None = None,
    directory: str = "",
    suffix: str = "",
):
    """Path to a runtime file, following naming conventions

    Parameters
    ----------

    file_id:
        The file to be accessed, one of:
    PLACEHOLDER FOR FILES

        Alternatively, give a file basename ending in '.'`extension`.  The
        basename will be pre- and suffixed, and sorted into data, align, or
        amplitude folder, if 'iteration' is 0, >0, or None, respectively
    station:
        Station name, required for:
        STATION FILES

    phase:
        Seismic phase, required for:
        PHASE FILES

    n_align:
        Alignment iteration, required for:
        PHASE FILES

    directory:
        Name of the root directory
    suffix:
        String to append to the basename, before the file ending. A single
        leading '-' will prepended (but given leading '-' stripped).

    Returns
    -------
    fpath: Path
        Path to the file
    """

    folder = Path(directory)

    if phase:
        if not phase.startswith("P") and not phase.startswith("S"):
            raise ValueError(f"'phase' must start with 'P' or 'S', not: {phase}")

    # Sort in the right subfolder
    if file_id == "config" or file_id == "exclude":
        # Config and exclude in root folder
        pass

    elif file_id in ["event", "station", "phase", "reference_mt"]:
        folder /= "data"

    elif file_id in [
        "relative_mt",
        "bootstrap_mt",
        "mt_summary",
        "bootstrap_statistics",
        "amplitude_summary",
    ]:
        folder /= "result"

    elif (
        file_id.startswith("amplitude_")
        or file_id.startswith("moment_")
        or file_id.startswith("bandpass")
    ):
        folder /= "amplitude"

    elif file_id.startswith("waveform_") or file_id == "combination":
        folder /= aligndir(n_align)

    elif "." in file_id:
        if n_align is not None:
            folder /= aligndir(n_align)
        else:
            folder /= "amplitude"

    else:
        folder /= aligndir(n_align)

    # Assemble the name
    if file_id in basenames:
        fpath = Path(basenames[file_id][1])

    elif file_id in basenames_phase:
        if not phase:
            raise ValueError("'phase' is required")
        fpath = Path(f"{phase}-{basenames_phase[file_id][1]}")

    elif file_id in basenames_phase_station:
        if not phase or not station:
            if file_id == "waveform_header":
                fpath = Path(f"default-{basenames_phase_station[file_id][1]}")
            else:
                raise ValueError("'phase' and 'station' are required")
        else:
            fpath = Path(
                f"{join_waveid(station,phase)}-{basenames_phase_station[file_id][1]}"
            )

    elif "." in file_id:
        # Custom file ID, with suffix
        if phase and not station:
            fpath = Path(f"{phase}-{file_id}")
        elif station and not phase:
            fpath = Path(f"{station}-{file_id}")
        elif station and phase:
            fpath = Path(f"{join_waveid(station, phase)}-{file_id}")
        else:
            fpath = Path(file_id)

    else:
        raise ValueError(f"Unrecognized 'file_id': {file_id}")

    if suffix:
        suffix = "-" + suffix.lstrip("-")

    path = folder / str(fpath).replace(fpath.suffix, suffix + fpath.suffix)

    logger.debug(f"File is: {path}")
    return path


def make_aligndir(iteration: int, directory=Path()) -> Path:
    """Create an alignment directory with the given alignment number"""

    aligndir = directory / f"align{iteration}"

    try:
        os.mkdir(aligndir)
        logger.debug(f"Made directory: {aligndir}")
    except FileExistsError:
        logger.debug(f"{aligndir} exists.")

    return aligndir


def init(directory: str | Path | None = None):
    """Initialize a working directory"""

    if directory is not None:
        directory = Path(directory)
        try:
            os.mkdir(directory)
            logger.debug(f"Made directory: {directory}")
        except FileExistsError:
            logger.debug(f"{directory} exists. Continuing.")

    else:
        directory = Path()

    for subdir in ["data", "align1", "amplitude", "result"]:
        try:
            os.mkdir(directory / subdir)
            logger.debug(f"Made directory: {directory / subdir}")
        except FileExistsError:
            logger.debug(f"{directory / subdir} exists. Continuing.")

    # Write the default files
    hdrf = file("waveform_header", directory=directory)
    conff = file("config", directory=directory)
    exclf = file("exclude", directory=directory)

    try:
        Config().to_file(conff)
    except FileExistsError:
        logger.debug(f"{conff} exists. Continuing.")

    try:
        Header().to_file(hdrf)
    except FileExistsError:
        logger.debug(f"{hdrf} exists. Continuing.")

    if not exclf.exists():
        with open(exclf, "w") as fid:
            yaml.safe_dump(exclude, fid)
    else:
        logger.debug(f"{exclf} exists. Continuing.")
    logger.info(f"Working directory is complete: {directory}")


# Now fill actual file names and description into the doc
file.__doc__ = file.__doc__.replace(
    "    PLACEHOLDER FOR FILES",
    "\n".join(f"            * '{k}': {v[0]}" for k, v in basenames.items())
    + "\n"
    + "\n".join(f"            * '{k}': {v[0]}" for k, v in basenames_phase.items())
    + "\n"
    + "\n".join(
        f"            * '{k}': {v[0]}" for k, v in basenames_phase_station.items()
    ),
)

file.__doc__ = file.__doc__.replace(
    "PHASE FILES", ", ".join(f"{key}" for key in basenames_phase)
)

file.__doc__ = file.__doc__.replace(
    "STATION FILES", ", ".join(f"{key}" for key in basenames_phase_station)
)


### Prefixes


def join_phaseid(event_index: int, station: str, phase: str) -> str:
    """Join event, station and phase names to phase identifier"""
    return f"{event_index}_{station}_{phase}"


def split_phaseid(phase_id: str) -> tuple[int, str, str]:
    """Split phase identifier into eventID, station and phase"""
    event_index, station, phase = phase_id.split("_")[:3]
    return int(event_index), station, phase


def join_waveid(station: str, phase: str) -> str:
    """Join station and phase names to waveform identifier"""
    return f"{station}_{phase}"


def split_waveid(wave_id: str) -> tuple[str, str]:
    """Split waveform identifier into station and phase"""
    station, phase = wave_id.split("_")[:2]
    return station, phase


### Objects

Station = namedtuple("Station", ["north", "east", "depth", "name"])
Station.__doc__ = """Coordinates and name of one seismic station

    Attributes
    ----------
    north, east, depth: float
        Coordinates (meter)
    name: str
        Unique name used for referencing
    """

Event = namedtuple("Event", ["north", "east", "depth", "time", "mag", "name"])
Event.__doc__ = """Coordinates, time, magnitude and name of one seismic event

    Attributes
    ----------
    north, east, depth: float
        Coordinates (meter)
    time: float
        Origin time (seconds)
    mag: float
        Magnitude
    name: str
        Unique name used for referencing
    """

Phase = namedtuple("Phase", ["time", "azimuth", "plunge"])
Phase.__doc__ = """Arrival time and take-off angle of one seismic phase

    Attributes
    ----------
    time: float
        Arrival time (seconds)
    azimuth: float
        Take-off angle azimuth (degree east of North)
    plunge: float
        Take-off angle plunge (degree down from horizontal)
    """
# TODO: implement polarities
# Phase = namedtuple("Phase", ["time", "azimuth", "plunge", "polarity"])
# polarity: str
# First motion polarity ('+', '-', or 'o')

MT = namedtuple("MT", ["nn", "ee", "dd", "ne", "nd", "ed"])
MT.__doc__ = """A seismic moment tensor

    Attributes
    ----------
    nn, ee, dd, ne, nd, ed
        Components in North-East-Down coordinates (Nm)
    """

P_Amplitude_Ratio = namedtuple(
    "P_Amplitude_Ratio",
    [
        "station",
        "phase",
        "event_a",
        "event_b",
        "amp_ab",
        "misfit",
        "correlation",
        "sigma1",
        "sigma2",
        "highpass",
        "lowpass",
    ],
)
P_Amplitude_Ratio.__doc__ = """P-wave amplitude ratio observation

    Attributes
    ----------
    station: str
        Unique station name
    phase: str
        Phase identifier starting with ``P``
    event_a, event_b: int
        Event indices
    amp_ab: float
        Amplitude ratio
    misfit: float
        Reconstruction misfit
    correlation: float
        Correlation coefficient of the reconstruction
    sigma1, sigma2: float
        First and second singular value of the seismogram decomposition
    highpass, lowpass: float
        Filter corners at which the amplitude as astimated
    """

S_Amplitude_Ratios = namedtuple(
    "S_Amplitude_Ratios",
    [
        "station",
        "phase",
        "event_a",
        "event_b",
        "event_c",
        "amp_abc",
        "amp_acb",
        "misfit",
        "correlation",
        "sigma1",
        "sigma2",
        "sigma3",
        "highpass",
        "lowpass",
    ],
)

S_Amplitude_Ratios.__doc__ = """S-wave amplitude ratio observations

    Attributes
    ----------
    station: str
        Unique station name
    phase: str
        Phase identifier starting with ``S``
    event_a, event_b, event_c: int
        Event indices
    amp_abc: float
        Amplitude of event `b` in `a` assuming the third event is `c`
    amp_acb: float
        Amplitude of event `c` in `a` assuming the third event is `b`
    misfit: float
        Reconstruction misfit
    correlation: float
        Correlation coefficient of the reconstruction
    sigma1, sigma2, sigma3: float
        First, second and third singular value of the seismogram decomposition
    highpass, lowpass: float
        Filter corners at which the amplitude as astimated
    """


class Exclude(TypedDict, total=True):
    """
    Observations to exclude from processing
    """

    station: list[str]
    """Station names"""

    event: list[int]
    """Events by index"""

    waveform: list[str]
    """Phases ('P' or 'S') on a station, given as Waveform ID (e.g ``STA_P``)"""

    phase_manual: list[str]
    """Phase observation given as Phase ID (e.g. ``0_STA_P``) of one event on
    one station to exclude from waveform alignment"""

    phase_auto_nodata: list[str]
    """Phase observation to exclude due to absent or corrupt data."""

    phase_auto_snr: list[str]
    """Phase observation to exclude due to low signal-to-noise ratio."""

    phase_auto_cc: list[str]
    """Phase observation to exclude due to correlation coefficient."""

    phase_auto_ecn: list[str]
    """Phase observation to exclude due to low expansion coefficient norm."""


# The one exclude dictionary we are going to use.
exclude = Exclude(
    station=[],
    event=[],
    waveform=[],
    phase_manual=[],
    phase_auto_nodata=[],
    phase_auto_snr=[],
    phase_auto_cc=[],
    phase_auto_ecn=[],
)

# Attributes set in the global configuration file
_config_args_comments = {
    "event_file": (
        "str",
        """
Input files
-----------

Path to the seismic event catalog, e.g. 'data/events.txt'""",
    ),
    "station_file": (
        "str",
        """
Path to the station location file, e.g. 'data/stations.txt'""",
    ),
    "phase_file": (
        "str",
        """
Path to the phase file, e.g. 'data/phases.txt'""",
    ),
    "reference_mt_file": (
        "str",
        """
Path to the reference moment tensor file, e.g. 'data/reference_mt.txt'""",
    ),
    "exclude_files": (
        "list",
        """
List of files to read exluded events and phases, e.g. ['exclude.yaml']""",
    ),
    "harvard_convention": (
        "bool",
        """
Read and write moment tensors in Harvard Up-South-East rather convention.
False assumes the components to be nn, ee, dd, ne, nd, ed.
True assumes rr, tt, ff, rt, rf, tf""",
    ),
    "loglevel": (
        "str",
        """
Runtime options
---------------

Logging verbosity for relMT modules. One of 'DEBUG', 'INFO', 'WARNING', 'ERROR',
'CRITICAL', 'NOTSET'""",
    ),
    "ncpu": (
        "int",
        """
Number of threads to use in some parallel computations""",
    ),
    "lag_times": (
        "list[str]",
        """
Align parameters
--------------------

Which MCCC lag times to write out. List any of:

   - 'P': P lag times
   - 'S-median': median of S lag time triplets
   - 'S-residual': S lag times with lowest residuals
   - 'S-cc': S lag times with highest cross-correlation values""",
    ),
    "amplitude_suffix": (
        "str",
        """
Amplitude parameters
--------------------

Suffix appended to files, naming the parameters parsed to 'amplitude'""",
    ),
    "amplitude_filter": (
        "str",
        """
Filter method to apply for amplitude measure. One of:

   - 'manual': Use 'highpass' and 'lowpass' of the waveform header files.
   - 'auto': compute filter corners using the "auto" options below
   - 'constrained': As 'auto', but read constraints on high- and lowpass from
     header variables 'min_amp_highpass' and 'max_amp_lowpass'.""",
    ),
    "auto_highpass_periods": (
        "float",
        """
The highpass filter corner allows not fewer than this  many signal periods
within a phase window. Heuristic approach to eliminate low-frequency noise. A
larger number means a higher highpass, narrower bandpass:
highpass = `auto_highpass_periods` / (`phase_end` - `phase_start`).""",
    ),
    "auto_lowpass_method": (
        "str",
        """
Method to estimate low-pass filter that eliminates the source time function. One
of:

   - 'fixed': Use the value 'fixed_lowpass'
   - 'corner': Estimate from apparent corner frequency in event spectrum.
     Requires 'auto_lowpass_stressdrop_range'
   - 'duration': Filter by 1/source duration of event magnitude. """,
    ),
    "fixed_lowpass": (
        "float",
        """
Provide a fixed lowpass filter corner for all events.
(requires auto_lowpass_method: 'fixed')""",
    ),
    "auto_lowpass_stressdrop_range": (
        "[float, float]",
        """
When estimating the low-pass frequency of an event as the corner frequency
(auto_lowpass_method: 'corner'), assume a stress drop within this range (Pa).
When second value is less or equal first value, use the first value as the fixed
stress drop""",
    ),
    "auto_lowpass_vs": (
        "float",
        """
When estimating the low-pass frequency of an event as the corner frequency
(auto_lowpass_method: 'corner'), use this near source S-wave velocity (m/s) to
constrain the corner frequency estimate from spectrum""",
    ),
    "auto_bandpass_snr_target": (
        "float",
        """
Include frequencies with this signal-to-noise ratio to optimal bandpass filter.
Respects low-pass constraint. If not supplied, do not attempt to optimize
passband.""",
    ),
    "lowpass_event_phase_quantile": (
        "float",
        """
Find the lowpass filter that is common to one phase of one event across all
stations. Use the given quantile of the previously assigned lowpasses. `0`
indicates minimum value, `0.5` median, `1` maximum value. The criterion is
applied after the individual waveform bandpasses are calculated or loaded
from file.""",
    ),
    "amplitude_measure": (
        "str",
        """
Method to measure relative amplitudes. One of:

   - 'indirect': Estimate relative amplitude as the ratio of principal seismogram
     contributions to each seismogram.
   - 'direct': Compare each event combination separately.""",
    ),
    "min_dynamic_range": (
        "float",
        """
Minimum ratio (dB) of low- / high-pass filter bandwidth in an amplitude ratio
measurement. When positive, discard observation outside dynamic range. When
negative, lower the high-pass until the (positive) dynamic range is reached.""",
    ),
    "discard_misfit": (
        "float",
        """
Minimum amplitude misfit to discard after amplitude computation. Useful to
reduce size of the amplitude files.""",
    ),
    "admit_suffix": (
        "str",
        """
Admission parameters
-------------------------

Suffix appended to the amplitude suffix, naming the admission parameters
parsed to 'admit'""",
    ),
    "max_amplitude_misfit": (
        "float",
        """
Discard amplitude measurements with a higher misfit than this. Applies only to P
amplitudes if 'max_s_amplitude_misfit' is given.""",
    ),
    "max_s_amplitude_misfit": (
        "float",
        """
When given, discard S amplitude measurements with a higher misfit.
'max_amp_misfit' then only applies to P amplitudes. When not given, use
'max_amp_misfit' instead.""",
    ),
    "max_s_sigma1": (
        "float",
        """
Maximum first normalized singular value allowed for S-wave reconstruction. A
value of 1 indicates that S-waveform adheres to rank-1 rather than rank-2 model.
The relative amplitudes Babc and Bacb are then not linearly independent.""",
    ),
    "max_magnitude_difference": (
        "float",
        """
Maximum difference in magnitude between two events to allow an amplitude
measurement.""",
    ),
    "max_event_distance": (
        "float",
        """
Maximum allowed distance (m) between two events to allow an amplitude
measurement.""",
    ),
    "min_shared_path": (
        "float",
        """
Minimum shared path length fraction between events and station to allow an
amplitude measurement. `1` indicates co-located events, `0` indicates
inter-event distance equals event-station distance""",
    ),
    "min_equations": (
        "int",
        """
Minimum number of equations required to constrain one moment tensor""",
    ),
    "min_stations": (
        "int",
        """
Minimum number of stations required to constrain one moment tensor""",
    ),
    "max_gap": (
        "float",
        """
Maximum azimuthal gap allowed for one moment tensor""",
    ),
    "two_s_equations": (
        "bool",
        """
Use two equations per S-amplitude observation triplet (`False` only includes the
one with the highest norm of the polarization vector).""",
    ),
    "max_p_equations": (
        "int",
        """
Maximum number of P-wave equations in the linear system. If more are available,
iteratively discard those with redundant observations, on stations with many
observations, and with a higher misfit.""",
    ),
    "max_s_equations": (
        "int",
        """
As `max_p_equations`, but for S equations. A negative number is interpreted as
factor of used P-equations (e.g. `-2` uses twice the number of P equations)""",
    ),
    "keep_events": (
        "list",
        """
When reducing number of equations, increase importance of these events by not
counting them in the redundancy score. Use to keep more equations e.g. for the
reference event or specific events of interest.""",
    ),
    "equation_batches": (
        "int",
        """
When reducing the number of S-wave equations, rank observations iteratively this
many times by redundancy and remove the most redundant ones. A lower number is
faster, but may result in discarding less-redundant observations.""",
    ),
    "result_suffix": (
        "str",
        """
Solve parameters
----------------

Suffix appended to amplitude and admit suffices indicating the parameter set parsed
to 'solve'""",
    ),
    "reference_mts": (
        "list",
        """
Event indices of the reference moment tensor(s) to use""",
    ),
    "reference_weight": (
        "float",
        """
Weight of the reference moment tensor""",
    ),
    "mt_constraint": (
        "str",
        """
Constrain the moment tensor. 'none' or 'deviatoric'""",
    ),
    "min_amplitude_misfit": (
        "float",
        """
Minimum misfit to assign a full weight of 1. Weights are scaled linearly from
`min_amplitude misfit` = 1 to `max_amplitude_misfit` = `min_amplitude_weight`""",
    ),
    "min_amplitude_weight": (
        "float",
        """
Lowest weight assigned to the maximum amplitude misfit""",
    ),
    "bootstrap_samples": (
        "int",
        """
Number of samples to draw for calculating uncertainties. If not given, do not
bootstrap.""",
    ),
}


class Config:
    """Configuration for `relMT`"""

    __doc__ += "\n\nParameters\n"
    __doc__ += "----------\n"
    __doc__ += "\n"
    __doc__ += "".join(
        f"{key}:\n    "
        + doc.split("\n\n")[-1].strip("\n").replace("\n", "\n    ")
        + "\n"
        for key, (_, doc) in _config_args_comments.items()
    )
    __doc__ += "\n"
    __doc__ += "Raises\n"
    __doc__ += "------\n"
    __doc__ += "KeyError:\n    If unknown keywords are present\n"
    __doc__ += "TypeError:\n    If input value is of wrong type\n"
    __doc__ += "\n"

    # Valid arguments for this class (different for header)
    _valid_args = _config_args_comments

    def __init__(
        self,
        event_file: str | None = None,
        station_file: str | None = None,
        phase_file: str | None = None,
        reference_mt_file: str | None = None,
        exclude_files: list[str] | None = None,
        harvard_convention: bool | None = None,
        lag_times: list[str] | None = None,
        amplitude_suffix: str = "",
        admit_suffix: str = "",
        result_suffix: str = "",
        loglevel: str | None = None,
        reference_mts: list[int] | None = None,
        mt_constraint: str | None = None,
        reference_weight: float | None = None,
        amplitude_filter: str | None = None,
        auto_highpass_periods: float | None = None,
        auto_lowpass_method: str | None = None,
        fixed_lowpass: float | None = None,
        auto_lowpass_stressdrop_range: tuple[float, float] | None = None,
        auto_lowpass_vs: float | None = None,
        auto_bandpass_snr_target: float | None = None,
        lowpass_event_phase_quantile: float | None = None,
        amplitude_measure: str | None = None,
        min_dynamic_range: float | None = None,
        discard_misfit: float | None = None,
        min_amplitude_misfit: float | None = None,
        max_amplitude_misfit: float | None = None,
        max_s_amplitude_misfit: float | None = None,
        min_amplitude_weight: float | None = None,
        max_s_sigma1: float | None = None,
        max_magnitude_difference: float | None = None,
        max_event_distance: float | None = None,
        min_shared_path: float | None = None,
        two_s_equations: bool | None = None,
        max_p_equations: int | None = None,
        max_s_equations: int | None = None,
        keep_events: list[int] | None = None,
        equation_batches: int | None = None,
        min_equations: int | None = None,
        min_stations: int | None = None,
        max_gap: float | None = None,
        bootstrap_samples: int | None = None,
        ncpu: int | None = None,
    ):
        """Initialize configuration with validated relMT options"""
        for key, value in locals().items():
            if key != "self":
                self[key] = value

    def __setitem__(self, key, value):
        """Validate and assign configuration value

        Parameters
        ----------
        key:
            Name of the configuration field
        value:
            Value to store; is type-cast to the expected type when possible

        Raises
        ------
        TypeError:
            If a value cannot be cast to the expected type
        ValueError:
            If a value violates a set of allowed choices
        """
        # Only defined keys are allowed
        if key not in self._valid_args:
            msg = f"Found unknown key: '{key}'. Ignoring."
            logger.warning(msg)
            return

        if value is None:
            # Try to fill in default value
            try:
                value = default.config[key]
            except KeyError:
                # Don't attempt to cast not-set values
                self.__setattr__(key, value)
                return

        # If not None, get type from _config_attr_comments
        for attr in self._valid_args:
            if key == "auto_lowpass_stressdrop_range":
                value = [float(value[0]), float(value[1])]
            elif key in ["events_", "keep_events", "reference_mts"]:
                value = [int(val) for val in value]
            elif key in ["lag_times" or "exclude_files"]:
                if type(value) == str:
                    value = [value]
                elif value is None:
                    value = []
                else:
                    value = [str(val) for val in value]
            elif key == attr:
                typ = __builtins__[self._valid_args[attr][0]]
                # Cast input to type
                try:
                    value = typ(value)
                except ValueError:
                    msg = f"Unable to cast value '{value}' of '{key}' to type: {typ}"
                    raise TypeError(msg)

        if key == "loglevel" and isinstance(value, str):
            value = value.upper()

        self._check_choices(key, value)
        self.__setattr__(key, value)
        if key == "loglevel":
            set_loglevel(value)

    def __getitem__(self, key):
        """Return configuration value for ``key``"""
        return self.__getattribute__(key)

    def __iter__(self):
        """Yield configuration keys which are not None"""
        for key in self._valid_args:
            if self[key] is not None:
                yield key

    def __repr__(self):
        """Machine-readable representation of the configuration"""
        out = f"{__name__}.Config(\n"
        out += "\n".join(
            f"    {key}={value.__repr__()}," for key, value in self.items()
        )
        out += "\n"
        out += ")"
        return out

    def __str__(self):
        """Human-readable configuration with inline comments"""
        out = "# relMT configuration\n"
        for key in self._valid_args:
            # Print the comment
            out += "\n# ".join(self._valid_args[key][1].split("\n"))
            out += "\n"
            out += "# (" + self._valid_args[key][0] + ")\n"

            # Print the key, value pair
            out += f"{key}: {self[key] if self[key] is not None else ''}\n"
        return out

    def __len__(self):
        """Number of set parameters"""
        return len(self.__dict__)

    def __eq__(self, other):
        """Both Config have same length and all elements are equal"""
        return len(self) == len(other) and all(
            sv == ov for sv, ov in zip(self.values(), other.values())
        )

    def _check_choices(self, key, value):
        """Check arguments that allow for a set of choices"""

        if value is None:
            return

        if key == "loglevel":
            if isinstance(value, str):
                normalized = value.upper()
                if normalized not in _LEVEL_NAME_MAP:
                    raise ValueError(
                        f"Unknown 'loglevel': {value}. Must be one of: {', '.join(sorted(_LEVEL_NAME_MAP))}."
                    )
            elif isinstance(value, int):
                if value not in _LEVEL_NAME_MAP.values():
                    raise ValueError(
                        f"Unknown numeric 'loglevel': {value}. Must match standard logging levels."
                    )
            else:
                raise TypeError(
                    f"Unknown type for 'loglevel': {type(value)!r}. Expected str or int."
                )
            return

        if key == "mt_constraint" and value not in ["none", "deviatoric"]:
            raise ValueError(
                f"Unknown 'mt_constraint': {value}. " "Must be 'none' or 'deviatoric'."
            )
        if key == "amplitude_measure" and value not in ["direct", "indirect"]:
            raise ValueError(
                f"Unknown 'amplitude_measure': {value}. "
                "Must be 'direct' or 'indirect'."
            )
        if key == "amplitude_filter" and value not in ["manual", "auto", "constrained"]:
            raise ValueError(
                f"Unknown 'amplitude_filter': {value}. "
                "Must be 'manual', 'auto', or 'constrained'."
            )
        if key == "auto_lowpass_method" and value not in [
            "duration",
            "corner",
            "fixed",
        ]:
            raise ValueError(
                f"Unknown 'auto_lowpass_method': {value}. "
                "Must be 'duration', 'corner', or 'fixed'."
            )
        if key == "phase" and not (value.startswith("P") or value.startswith("S")):
            raise ValueError(f"Unknown 'phase': {value}. Must be 'P' or 'S'.")

        return

    def to_file(self, filename: str | Path, overwrite: bool = False):
        """
        Save configuration to .yaml file

        Parameters
        ----------
        filename:
            Name of the file. File ending '.yaml' will be appended if absent.
        overwrite:
            Overwrite file in case it exists

        Raises
        ------
        FileExistsError:
            When file exists and overwrite is `False`
        """

        filename = str(filename)

        if not filename.endswith(".yaml"):
            filename += ".yaml"

        if Path(filename).exists() and not overwrite:
            raise FileExistsError(
                f"Set 'overwrite=True' if you wish to overwrite: {filename}"
            )

        buf = self.__str__()
        with open(filename, "w") as fid:
            fid.write(buf)

        logger.info(f"Configuration written to: {filename}")

    def update_from_file(self, filename: str | Path, overwrite: bool = True):
        """
        Update configuration from .yaml file

        Parameters
        ----------
        filename:
            Name of the configuration file
        overwrite:
            When keyword is already present in config, overwrite its value from
            file
        """
        with open(str(filename), "r") as fid:
            buf = yaml.safe_load(fid)

        for key, value in buf.items():
            if key not in self.keys() or self[key] is None:
                self[key] = value
            elif overwrite and value is not None:
                self[key] = value

        return self

    def update(self, other: dict):
        """
        Add and, if present, replace configuration keys

        Parameters
        ----------
        other:
            Dictionary holding valid key, value pairs
        """
        for key, value in other.items():
            self[key] = value

    def keys(self):
        """Return non-empty configuration keys"""
        return [key for key in self.__dict__.keys() if self[key] is not None]

    def items(self):
        """Iterator over key, value pairs where value is set"""
        return [(key, value) for key, value in self.__dict__.items()]

    def values(self):
        """List of configuration values that are not ``None``"""
        return [value for value in self.__dict__.values() if value is not None]

    def get(self, value, default):
        """Return value of key or a default when unset"""
        return_value = self.__dict__.get(value, default)
        if return_value is None and default is not None:
            # We found a None, which Config should only return if explicitly
            # asked for
            return_value = default
        return return_value

    def kwargs(self, function: Callable):
        """
        Return only the keyword arguments that are expected by function
        """

        # Arguments defined in function signature
        fun_args = inspect.signature(function).parameters.keys()

        return {key: value for key, value in self.items() if key in fun_args}


# Attributes that must be present in station header file
_header_args_comments = {
    "station": (
        "str",
        """
Station code""",
    ),
    "phase": (
        "str",
        """
Seismic phase type (ex. 'P', 'S', 'Pn', 'Pg')""",
    ),
    "matlab_variable": (
        "str",
        """
If we are reading a MATLAB .mat file, name of the variable that holds the
waveform array""",
    ),
    "components": (
        "str",
        """
One-character component names ordered as in the waveform array, as one string
(e.g. 'ZNE')""",
    ),
    "sampling_rate": (
        "float",
        """
Sampling rate of the seismic waveform (Hertz)""",
    ),
    "data_window": (
        "float",
        """
Time window symmetric about the phase pick (i.e. pick is near the center
sample) (seconds)""",
    ),
    "phase_start": (
        "float",
        """
Start of the phase window before the arrival time pick (negative seconds before
pick)""",
    ),
    "phase_end": (
        "float",
        """
End of the phase window after the arrival time pick (seconds after pick)""",
    ),
    "taper_length": (
        "float",
        """
Combined length of taper that is applied at both ends beyond the phase window
(seconds)""",
    ),
    "highpass": (
        "float",
        """
Common high-pass filter corner of the waveform (Hertz)""",
    ),
    "lowpass": (
        "float",
        """
Common low-pass filter corner of the waveform (Hertz)""",
    ),
    "null_threshold": (
        "float",
        """
Regard absolute amplitudes at and below this value as null for event exclusion""",
    ),
    "min_signal_noise_ratio": (
        "float",
        """
Minimum allowed signal-to-noise ratio (dB) of signals for event exclusion""",
    ),
    "min_correlation": (
        "float",
        """
Minimum allowed absolute averaged correlation coefficient of a waveform for
event exclusion""",
    ),
    "min_expansion_coefficient_norm": (
        "float",
        """
Minimum allowed expansion coefficient norm of a waveform for event exclusion""",
    ),
    "keep_events": (
        "list",
        """
Events not to exclude even though they do not pass none of the above thresholds""",
    ),
    "combine_neighbors": (
        "int",
        """
Combine this many nearest neighboring events. Ignored when using
'combinations_from_file'.""",
    ),
    "combinations_from_file": (
        "bool",
        """
Combine event pairs stored in file 'STATION_PHASE-combination.txt'""",
    ),
    "min_amp_highpass": (
        "float",
        """
Minimum highpass filter corner (Hertz) used by `relmt amplitude` when
'amplitude_filter' is 'constrained'""",
    ),
    "max_amp_lowpass": (
        "float",
        """
Maximum lowpass filter corner (Hertz) used by `relmt amplitude` when
'amplitude_filter' is 'constrained'""",
    ),
    "events_": (
        "list",
        """
Event numbers corresponding to the first dimension of the waveform array. Only
edit when constructing the waveform array.""",
    ),
}


class Header(Config):
    """Waveform Header for relMT"""

    __doc__ += "\n\nParameters\n"
    __doc__ += "----------\n"
    __doc__ += "\n"
    __doc__ += "".join(
        f"{key}:\n    "
        + doc.split("\n\n")[-1].strip("\n").replace("\n", "\n    ")
        + "\n"
        for key, (_, doc) in _header_args_comments.items()
    )
    __doc__ += "\n"
    __doc__ += "Raises\n"
    __doc__ += "------\n"
    __doc__ += "KeyError\n    If unknown keywords are present\n"
    __doc__ += "TypeError\n    If input value is of wrong type\n"
    __doc__ += "\n"

    # Valid arguments for this class (different for header)
    _valid_args = _header_args_comments

    def __init__(
        self,
        station: str | None = None,
        phase: str | None = None,
        components: str | None = None,
        matlab_variable: str | None = None,
        sampling_rate: float | None = None,
        data_window: float | None = None,
        phase_start: float | None = None,
        phase_end: float | None = None,
        taper_length: float | None = None,
        highpass: float | None = None,
        lowpass: float | None = None,
        null_threshold: float | None = None,
        min_signal_noise_ratio: float | None = None,
        min_correlation: float | None = None,
        min_expansion_coefficient_norm: float | None = None,
        keep_events: list | None = None,
        combine_neighbors: int | None = None,
        combinations_from_file: bool | None = None,
        min_amp_highpass: float | None = None,
        max_amp_lowpass: float | None = None,
        events_: list[int] | None = None,
    ):
        """Initialize waveform header with station- and phase-specific settings"""
        for key, value in locals().items():
            if key != "self":
                self[key] = value

    def __repr__(self):
        """Machine-readable representation of the header"""
        out = f"{__name__}.Header(\n"
        out += "\n".join(
            f"    {key}={value.__repr__()}," for key, value in self.items()
        )
        out += "\n"
        out += ")"
        return out

    def __str__(self):
        """Human-readable header with documentation copied inline"""
        out = "# relMT waveform header\n"
        for key in self._valid_args:
            # Print the comment
            out += "\n# ".join(self._valid_args[key][1].split("\n"))
            out += "\n"
            out += "# (" + self._valid_args[key][0] + ")\n"

            # Print the key, value pair
            out += f"{key}: {self[key] if self[key] is not None else ''}\n"
        return out

    def validate(self):
        """Check if all arguments are valid"""
        if (
            self["phase_start"] is not None
            and self["phase_end"] is not None
            and self["phase_start"] >= self["phase_end"]
        ):
            raise ValueError(
                f"'phase_start' ({self['phase_start']}) must be smaller than "
                f"'phase_end' ({self['phase_end']})."
            )
        if (hp := self["highpass"]) is not None and (lp := self["lowpass"]) is not None:
            if hp > lp:
                raise ValueError(
                    f"'lowpass' ({lp} Hz) must be larger than 'highpass' ({hp} Hz)"
                )
        return True


# Iterators
def iterate_waveid(directory: Path, iteration: int, excl: Exclude = exclude) -> list:
    """Get the waveform IDs present in alignment directory.

    Excluding those in the exclude file.
    """
    wvdir = directory / aligndir(iteration)

    # Numpy and Matlab files
    suf = "-" + basenames_phase_station["waveform_array"][1].rstrip(".npy")
    wvfiles = list(wvdir.glob(f"*{suf}.npy")) + list(wvdir.glob(f"*{suf}.mat"))
    wvids = set(wvfile.stem.split(suf)[0] for wvfile in wvfiles)
    wvids = wvids - set(excl["waveform"])
    wvids = [wvid for wvid in wvids if split_waveid(wvid)[0] not in excl["station"]]
    return wvids


def iterate_event_pair(nev: int, event_list: list[int] | range | None = None):
    """
    Yield event pairs and corresponding indices into event_list

    Parameters
    ----------
    nev:
        Total number of events  (= highest event index)
    event_list:
        Reduced set of events to iterate (Default: range(nev))

    Yields
    ------
    a, b: int
        Combinations of a and b
    ia, ib: int if `event_list` is not `None`
        Indices of a and b in `event_list`
    """

    if event_list is None:
        for a in range(nev - 1):
            for b in range(a + 1, nev):
                yield (a, b)
    else:
        for a in range(nev - 1):
            for b in range(a + 1, nev):
                ia = event_list[a]
                ib = event_list[b]
                yield (ia, ib)


def iterate_event_triplet(nev: int, event_list: list[int] | range | None = None):
    """
    Yield event triplets and corresponding indices into event_list

    Parameters
    ----------
    nev:
        Total number of events
    event_list:
        Reduced set of events to iterate (Default: range(nev))

    Yields
    ------
    a, b, c: int
        Indices of combinations of a, b, and c
    ia, ib, ic: int if `event_list` is not `None`
        Indices of a, b and c in `event_list`

    """

    if event_list is None:
        for a in range(nev - 2):
            for b in range(a + 1, nev - 1):
                for c in range(b + 1, nev):
                    yield (a, b, c)

    else:
        for a in range(nev - 2):
            for b in range(a + 1, nev - 1):
                for c in range(b + 1, nev):
                    try:
                        ia = event_list[a]
                        ib = event_list[b]
                        ic = event_list[c]
                        yield (ia, ib, ic)
                    except ValueError:
                        continue


def ijk_ccvec(ns: int) -> Generator[tuple[int, int, int]]:
    """Translate linear index n to cross correlation triplet indices ijk

    Yields all three permutations (i, j, k), (k, i, j) and (j, k i)
    """

    for i in range(ns - 2):
        for j in range(i + 1, ns - 1):
            for k in range(j + 1, ns):
                yield (i, j, k)
                yield (k, i, j)
                yield (j, k, i)


# TODO: Only make an 'extra' optional dependency
def _module_hint(module_name: str) -> str:
    """Reuturn hint on how to get module working"""

    dep = {
        "matplotlib": "plot",
        "multitaper": "spec",
        "obspy": "obspy",
        "pyrocko": "pyrocko",
        "utm": "geo",
    }

    msg = f"Could not import {module_name}.\n"
    msg += f"Please install relMT with optional {dep} dependencies:\n"
    msg += f"pip install .[{dep}]"

    return msg


_all_args_comments = {**_config_args_comments, **_header_args_comments}


def _doc_config_args(func):
    """Insert documentation of common arguments to function"""
    fun_args = inspect.getfullargspec(func).args

    @wraps(func)
    def wrap(*args, **kwargs):
        return func(*args, **kwargs)

    # Index of 'Returns' block of documentation
    iret = func.__doc__.find("    Returns")

    # Copy function until end of 'Parameter' block
    wrap.__doc__ = func.__doc__[: iret - 1]

    # Search function arguments for common ones
    for fun_arg in fun_args:
        if fun_arg in _all_args_comments:
            # Insert common argument documentation
            _, doc = _all_args_comments[fun_arg]
            wrap.__doc__ += f"    {fun_arg}:\n        {doc}\n"

    # copy remainder of doc
    wrap.__doc__ += func.__doc__[iret - 1 :]

    return wrap

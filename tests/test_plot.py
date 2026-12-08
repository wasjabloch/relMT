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
"""
Test the plotting functions
"""

import numpy as np
import pytest
from relmt import plot, signal, core
import matplotlib.pyplot as plt


def _2d_signal_to_plot():
    return np.vstack([signal.make_wavelet(64, 10, "sin", 30, 0, 0) for _ in range(5)])


def _3d_signal_to_plot():
    return np.array(
        [_2d_signal_to_plot(), _2d_signal_to_plot(), _2d_signal_to_plot()]
    ).transpose(
        (1, 0, 2)
    )  # Events, Channels, Samples


def test_section_3d(iplot=False):
    if iplot:
        plt.ion()

    wvarr = _3d_signal_to_plot()
    hdr = core.Header(
        station="STAT",
        phase="P",
        events_=[0, 1, 2, 6, 7],
        components="ZNE",
        sampling_rate=100,
    )

    plot.section_3d(wvarr)
    plot.section_3d(wvarr, **hdr.kwargs(plot.section_3d))
    plot.section_3d(wvarr, 0, **hdr.kwargs(plot.section_3d))
    plot.section_3d(wvarr, 1, **hdr.kwargs(plot.section_3d))

    _, ax = plt.subplots()
    plot.section_3d(wvarr, ax=ax)


def test_section_2d(iplot=False):
    if iplot:
        plt.ion()

    plot.section_2d(_2d_signal_to_plot())
    _, ax = plt.subplots()
    plot.section_2d(_2d_signal_to_plot(), ax=ax)


def test_section_2d_image(iplot=False):
    if iplot:
        plt.ion()

    plot.section_2d(_2d_signal_to_plot(), image=True, wiggle=False)


def test_alignment_pv_yticklabels_visible():
    arr = _3d_signal_to_plot()
    hdr = core.Header(
        station="STAT",
        phase="P",
        events_=[0, 1, 2, 6, 7],
        components="ZNE",
        sampling_rate=10,
        data_window=6.4,
        phase_start=-1.0,
        phase_end=2.0,
        taper_length=1.0,
        highpass=1.5,
        lowpass=2.0,
        null_threshold=0.0,
        min_signal_noise_ratio=0.0,
        min_correlation=0.5,
        min_expansion_coefficient_norm=0.5,
        combinations_from_file=False,
    )

    fig, axs = plot.alignment(arr, hdr)
    fig.canvas.draw()

    labels = axs["pv"].get_yticklabels()
    assert [label.get_text() for label in labels] == ["1", "2"]
    assert all(label.get_visible() for label in labels)

    plt.close(fig)


def test_p_reconstruction(iplot=False):
    n = 512
    Aab = 10
    wvA = signal.make_wavelet(n, 30, "sin", 60)
    wvB = (wvA + np.random.standard_normal(wvA.shape) / 10) / Aab

    if iplot:
        plt.ion()

    plot.p_reconstruction(wvA, wvB, Aab)
    plot.p_reconstruction(wvA, wvB, Aab, 100.0)
    plot.p_reconstruction(wvA, wvB, Aab, 100.0, (1, 2))

    _, axs = plt.subplots(1, 3)
    plot.p_reconstruction(wvA, wvB, Aab, 100.0, (1, 2), axs)


def test_s_reconstruction(iplot=False):
    n = 512
    Babc = 2
    Bacb = 5
    wvC = signal.make_wavelet(n, 30, "sin", 60)
    wvB = signal.make_wavelet(n, 60, "sin", 80)
    wvA = wvB * Babc + wvC * Bacb + np.random.standard_normal(wvC.shape)

    if iplot:
        plt.ion()

    plot.s_reconstruction(wvA, wvB, wvC, Babc, Bacb)
    plot.s_reconstruction(wvA, wvB, wvC, Babc, Bacb, 100.0)
    plot.s_reconstruction(wvA, wvB, wvC, Babc, Bacb, 100.0, (1, 2, 3))

    _, axs = plt.subplots(1, 4)
    plot.s_reconstruction(wvA, wvB, wvC, Babc, Bacb, 100.0, (1, 2, 3), axs)


@pytest.fixture
def plunge_distance_data():
    events = {
        10: core.Event(0, 0, 1000, 0, 1, "a"),
        20: core.Event(3000, 4000, 7000, 0, 1, "b"),
        30: core.Event(6000, 8000, -1000, 0, 1, "c"),
    }
    stations = {
        "AAA": core.Station(0, 0, -2000, "AAA"),
        "BBB": core.Station(6000, 8000, -3000, "BBB"),
        "UNUSED": core.Station(0, 0, 0, "UNUSED"),
    }
    phases = {
        "20_BBB_S": core.Phase(0, 180, -30),
        "10_AAA_P": core.Phase(0, 359, -60),
        "30_BBB_P": core.Phase(0, 190, 20),
        "20_AAA_P": core.Phase(0, 1, -10),
        "10_BBB_P": core.Phase(0, 170, -40),
        "30_AAA_S": core.Phase(0, 359, 40),
        "10_AAA_S": core.Phase(0, 1, -50),
    }
    return phases, events, stations


def test_plunge_distance_geometry_and_station_labels(plunge_distance_data):
    ax = plot.plunge_distance(*plunge_distance_data)
    try:
        np.testing.assert_allclose(
            ax.collections[0].get_offsets(),
            [[5, -30], [0, -60], [0, 20], [5, -10], [10, -40], [10, 40], [0, -50]],
        )
        np.testing.assert_allclose(
            ax.collections[0].get_array(), [7, 1, -1, 7, 1, -1, 1]
        )
        labels = {text.get_text(): text for text in ax.texts}
        assert set(labels) == {"AAA", "BBB"}
        np.testing.assert_allclose(labels["AAA"].xy, [3.75, -20])
        np.testing.assert_allclose(labels["BBB"].xy, [5, -50 / 3])
        assert all(label.arrow_patch is not None for label in labels.values())
        assert ax.yaxis_inverted()
        assert ax.get_legend() is None
        assert ax.figure.axes[-1].get_ylabel() == "Event depth (km)"
        ax.figure.canvas.draw()
    finally:
        plt.close(ax.figure)


@pytest.mark.parametrize("manual_axes", [False, True])
def test_plunge_distance_highlight_and_existing_axis(plunge_distance_data, manual_axes):
    if manual_axes:
        fig = plt.figure(figsize=(13, 4))
        ax = fig.add_axes((0.1, 0.15, 0.8, 0.75))
    else:
        fig, ax = plt.subplots(figsize=(13, 4))
    figures = plt.get_fignums()
    try:
        result = plot.plunge_distance(
            *plunge_distance_data,
            highlight=[30, 10, 999],
            ax=ax,
            scatter_kwargs={"s": 12, "cmap": "viridis", "vmin": -2, "vmax": 10},
        )
        assert result is ax
        assert plt.get_fignums() == figures
        assert len(ax.collections) == 3
        np.testing.assert_allclose(ax.collections[1].get_offsets(), [[0, 20], [10, 40]])
        np.testing.assert_allclose(
            ax.collections[2].get_offsets(), [[0, -60], [10, -40], [0, -50]]
        )
        assert not np.allclose(
            ax.collections[1].get_edgecolors(), ax.collections[2].get_edgecolors()
        )
        assert ax.collections[1].get_facecolors().size == 0
        assert [text.get_text() for text in ax.get_legend().get_texts()] == ["30", "10"]
        assert ax.get_legend().get_title().get_text() == "Event"
        assert ax.collections[0].get_cmap().name == "viridis"
        assert ax.collections[0].get_clim() == (-2, 10)
        np.testing.assert_allclose(ax.collections[0].get_sizes(), [12])
        polar_ax = next(panel for panel in fig.axes if panel.name == "polar")
        assert len(polar_ax.collections) == 3
        np.testing.assert_allclose(
            polar_ax.collections[1].get_offsets(),
            [[np.radians(190), 2], [np.radians(359), 1]],
        )
        for points, polar_points in zip(ax.collections, polar_ax.collections):
            np.testing.assert_allclose(
                points.get_edgecolors(), polar_points.get_edgecolors()
            )
        assert polar_ax.collections[0].norm is ax.collections[0].norm
        assert polar_ax.collections[0].get_cmap().name == "viridis"
        fig.canvas.draw()
    finally:
        plt.close(fig)


def test_plunge_distance_azimuth_distance_indices_and_labels(plunge_distance_data):
    phases, events, stations = plunge_distance_data
    # AAA is much farther away, despite its alphabetical and dictionary order.
    stations["AAA"] = core.Station(60000, 80000, -2000, "AAA")
    ax = plot.plunge_distance(phases, events, stations)
    try:
        polar_ax = next(panel for panel in ax.figure.axes if panel.name == "polar")
        points = polar_ax.collections[0]
        np.testing.assert_allclose(
            points.get_offsets()[:, 0], np.radians([180, 359, 190, 1, 170, 359, 1])
        )
        np.testing.assert_allclose(points.get_offsets()[:, 1], [1, 2, 1, 2, 1, 2, 2])
        np.testing.assert_allclose(points.get_array(), [7, 1, -1, 7, 1, -1, 1])
        assert polar_ax.get_theta_direction() == -1
        assert polar_ax.get_theta_offset() == np.pi / 2
        assert polar_ax.get_xlabel() == "Station distance index"
        labels = {text.get_text(): text for text in polar_ax.texts}
        assert set(labels) == {"AAA", "BBB"}
        # 359 and 1 degrees must average around north, not south.
        np.testing.assert_allclose(labels["AAA"].xy, [0, 2], atol=1e-12)
        bbb_azimuth, bbb_index = labels["BBB"].xy
        assert np.isclose(bbb_azimuth % (2 * np.pi), np.pi)
        assert bbb_index == 1
        assert all(label.arrow_patch is not None for label in labels.values())
        ax.figure.canvas.draw()
        assert polar_ax.get_position().x1 < ax.get_position().x0
    finally:
        plt.close(ax.figure)


def test_plunge_distance_single_observation_and_empty(plunge_distance_data):
    phases, events, stations = plunge_distance_data
    ax = plot.plunge_distance({"20_AAA_P": phases["20_AAA_P"]}, events, stations)
    try:
        assert len(ax.texts) == 1
        assert ax.texts[0].get_text() == "AAA"
        np.testing.assert_allclose(ax.texts[0].xy, [5, -10])
        ax.figure.canvas.draw()
    finally:
        plt.close(ax.figure)

    with pytest.raises(ValueError, match="must not be empty"):
        plot.plunge_distance({}, events, stations)


def test_bootstrap_matrix(iplot=False):
    mts = [core.MT(0, 0, 0, 0, 0, 0), core.MT(1, 1, 1, 1, 1, 1)]
    best_mt = core.MT(2, 2, 2, 2, 2, 2)
    takeoff = np.array([[0.0, 45.0], [90.0, 0.0]])

    fig, ax = plot.bootstrap_matrix(
        mts,
        plot_beachball=True,
        takeoff=takeoff,
        best_mt=best_mt,
        subplot_kwargs={"figsize": (3, 3)},
    )

    if iplot:
        fig.show()


def test_amplitudes_p_plot():
    amplitudes = [
        core.P_Amplitude_Ratio("AAA", "P", 1, 2, 2.0, 0.10, 0.9, 1.0, 0.5, 1.0, 5.0),
        core.P_Amplitude_Ratio("AAA", "P", 2, 3, 3.0, 0.30, 0.8, 1.0, 0.5, 1.0, 5.0),
        core.P_Amplitude_Ratio("BBB", "P", 3, 4, 4.0, 0.20, 0.7, 1.0, 0.5, 1.0, 5.0),
    ]

    fig, axs = plot.amplitudes(amplitudes)

    assert axs.shape == (4, 2)
    assert fig._suptitle.get_text() == "P-amplitudes"
    assert axs[0, 0].get_ylabel() == "Relative\namplitude"
    assert axs[1, 0].get_ylabel() == "Misfit $\mu$"
    assert axs[3, 0].get_xlabel() == "Observation"
    assert all(ax.get_yscale() == "log" for ax in axs[:2, :].flat)

    plt.close(fig)


def test_amplitudes_with_weights_and_norms():
    amplitudes = [
        core.S_Amplitude_Ratios(
            "AAA", "S", 1, 2, 3, 2.0, 1.5, 0.10, 0.9, 1.0, 0.5, 0.2, 1.0, 5.0
        ),
        core.S_Amplitude_Ratios(
            "AAA", "S", 2, 3, 4, 3.0, 2.0, 0.50, 0.8, 1.0, 0.5, 0.2, 1.0, 5.0
        ),
        core.S_Amplitude_Ratios(
            "BBB", "S", 4, 5, 6, 4.0, 2.5, 0.20, 0.7, 1.0, 0.5, 0.2, 1.0, 5.0
        ),
    ]
    weights = np.array([[0.1], [0.2], [0.3]])
    norms = np.array([[1.0], [0.5], [0.8]])

    fig, axs = plot.amplitudes(
        amplitudes,
        highlight=[2, 4, 6],
        title="Custom",
        weights=weights,
        norms=norms,
    )

    assert axs.shape == (6, 2)
    assert fig._suptitle.get_text() == "Custom"
    assert axs[4, 0].get_ylabel() == "Misfit\nweight"
    assert axs[5, 0].get_ylabel() == "Norm"
    assert axs[5, 0].get_xlabel() == "Observation"
    assert not axs[4, 1].axison
    assert not axs[5, 1].axison

    plt.close(fig)


def test_amplitudes_empty():
    try:
        plot.amplitudes([])
    except ValueError as exc:
        assert "must not be empty" in str(exc)
    else:
        raise AssertionError("Expected ValueError for empty amplitudes")


def test_amplitudes_invalid_panel_shape():
    amplitudes = [
        core.P_Amplitude_Ratio("AAA", "P", 1, 2, 2.0, 0.10, 0.9, 1.0, 0.5, 1.0, 5.0),
        core.P_Amplitude_Ratio("AAA", "P", 2, 3, 3.0, 0.30, 0.8, 1.0, 0.5, 1.0, 5.0),
        core.P_Amplitude_Ratio("BBB", "P", 3, 4, 4.0, 0.20, 0.7, 1.0, 0.5, 1.0, 5.0),
    ]

    try:
        plot.amplitudes(amplitudes, weights=np.ones((3, 4)))
    except ValueError as exc:
        assert "between 1 and 3 columns" in str(exc)
    else:
        raise AssertionError("Expected ValueError for invalid weights shape")

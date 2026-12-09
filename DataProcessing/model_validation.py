"""
model_validation.py

Compares the Greene model with a measurement, to see how well the model
describes the measured blood pressure.

The model and the measurement are compared on the same time axis: sample 1
with sample 1, sample 2 with sample 2, and so on. The model is NOT adjusted to
fit the measurement. Only the samples during Finapres calibrations are left
out, because the measurement has no real blood pressure there and we dont want to compare the model with a flat line. :)

Functions in this file:
    distribution  - median and percentile band of one curve over all subjects
    plot_distributions - MAP, HR and PP of all subjects (distribution) with the model on top
    valid_samples - which samples of the measurement can be used for the comparison
    compare       - Pearson correlation and RMSE between measurement and model. pearson correlation shows if the two curves
                    rise and fall at the same times, RMSE shows if the level is right.
    map_curve     - the MAP of each beat, as a curve with one value per sample
    heart_rate_curve - the heart rate of each beat (from the peaks), as a curve with one value per sample
    model_heart_rate_curve - the model heart rate straight from NEUROCONTROL (60 / T_beat), as a curve
    pulse_pressure_curve - the pulse pressure of each beat, as a curve with one value per sample
    phase_correlation - correlation of the changes (first derivative) in each Valsalva phase
    compare_all_subjects - runs the comparison for every subject, so you can get the mean and standard deviation.
                           Also keeps the curves of every subject for plotting
    per_subject   - groups the measurements of each person (subj 2.1 ... 2.4 -> subj 2)
    valsalva_phases - start and end time of each Valsalva phase
    plot_subject  - plots the blood pressure, MAP, HR and PP of one subject against the model
    plot_model_pressures - (a) the model aortic pressure (PA) over a few beats at rest,
                           (b) the same pressure through the whole Valsalva manoeuvre

Run this file directly to compare the model with all subjects, and then choose
a subject to plot.
"""
import seaborn.objects as so
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from load_model import run_greene_model, sample
from preprocessing import (DATA_DIR, data_files, load_data, read_vm_start, systolic_blood_peaks, choose_subject,
                           mean_artial_pressure, pulse_pressure, normal_beats, beat_averge, BEAT_WINDOW)

def distribution(curves, key, ylabel, ax):
    """
        curves : the curves of each subject, from compare_all_subjects \n
        key : which curve to show, e.g. "map_measurement" \n
        ylabel : label of the y-axis \n
        ax : the matplotlib axes to draw on \n

        Median and 16-84 percentile band of one curve over all subjects.
    """
    frames = []
    for name, c in curves.items():
        # The curves already skip the calibration beats and draw a straight line
        # across them, so the calibrations don't need to be removed here. Removing
        # them would make a subject drop out of the median for a few seconds,
        # and the median jumps every time that happens.
        # Only leave out the part before the first and after the last beat.
        used = np.where(c["valid"])[0]
        start, end = used[0], used[-1] + 1
        frames.append(pd.DataFrame({"subject": name,
                                    "time": c["t"][start:end],
                                    "signal": c[key][start:end]}))
    data = pd.concat(frames, ignore_index=True)

    p = so.Plot(data, x="time", y="signal")
    p = p.add(so.Band(), so.Perc([16, 84]))         # 16-84 percentile, ~±1 SD
    p = p.add(so.Line(), so.Agg("median"))
    p = p.label(x="Time [s]", y=ylabel)
    p.on(ax).plot()     # draw on the given axes; plt.show() is called by the caller
    return data         # the samples of all subjects, the band is computed from these


def plot_distributions(curves, fontsize=13, figsize=(7, 10)):
    """
        curves : the curves of each subject, from compare_all_subjects \n
        fontsize : size of all the text in the figure (the same as plot_model_pressures) \n

        Shows the distribution of MAP, heart rate and pulse pressure over all
        subjects in one figure, one curve per row, with the same time axis,
        and the model on top of it. The model heart rate is 60 / T_beat,
        straight from the model, averaged over BEAT_WINDOW beats like the measurement.
    """
    # (measurement key, model key, y-axis label) for each row
    panels = [("map_measurement", "map_model", "MAP [mmHg]"),
              ("hr_measurement", "hr_model", "HR [bpm]")]

    # The model is the same for every subject, only cut to the length of each
    # recording. Take it from the longest recording, so it covers the whole time axis
    longest = max(curves.values(), key=lambda c: len(c["t"]))

    # All curves are on the model time axis, so the strain starts at VM_START for every subject
    phases = valsalva_phases(VM_START)

    fig, axes = plt.subplots(len(panels), 1, sharex=True, figsize=figsize)
    for i, (ax, (key, model_key, ylabel)) in enumerate(zip(axes, panels)):
        data = distribution(curves, key, ylabel, ax=ax)                  # bands + median
        ax.set_title(f"({'abcdefgh'[i]})", fontsize=fontsize, fontweight="bold")   # (a), (b), ... above each plot
        ax.set_ylabel(ylabel, fontsize=fontsize)
        ax.tick_params(labelsize=fontsize)
        ax.plot(longest["t"], longest[model_key], color="tab:red", lw=1.5, label="Model")

        # How many model samples lie inside the 16-84 percentile band.
        # Same percentiles as so.Perc in distribution, so it is the band in the plot.
        # Only count the part that is shown (25-125 s, see set_xlim below)
        band = data.groupby("time")["signal"].quantile([0.16, 0.84]).unstack()
        band = band.loc[40:125]
        model = np.interp(band.index, longest["t"], longest[model_key])
        inside = (model >= band[0.16]) & (model <= band[0.84])
        print(f"{ylabel}: {inside.sum()}/{len(inside)} model samples inside the band ({inside.mean():.1%})")

        # One lightly coloured band per Valsalva phase, full height of the plot
        # (the same colours as in plot_subject)
        for i, (label, start, end) in enumerate(phases):
            ax.axvspan(start, end, color=f"C{i + 2}", alpha=0.15, linewidth=0)

    # Write I, II, III, IV centred in each band, near the top of the first plot.
    # get_xaxis_transform(): x in seconds, y from 0 (bottom) to 1 (top)
    for label, start, end in phases:
        axes[0].text((start + end) / 2, 0.97, label, transform=axes[0].get_xaxis_transform(),
                     ha="center", va="top", fontsize=fontsize, fontweight="bold")

    # Only the bottom plot needs the time axis, because the x-axis is shared.
    # seaborn turns the ticks back on for every plot, so hide them here
    for ax in axes[:-1]:
        ax.set_xlabel("")
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
    axes[-1].set_xlabel("Time [s]", fontsize=fontsize)

    # The x-axis is shared, so setting it on one plot sets it on all three
    axes[0].set_xlim(40, 120)

    # One legend for the whole figure, above the top plot (like plot_subject).
    # seaborn doesn't give its band and median line a label for the legend,
    # so make those two entries by hand (seaborn uses the first colour, C0)
    handles, labels = axes[0].get_legend_handles_labels()       # the Model line
    handles = [Line2D([0], [0], color="C0", lw=1.5),
               Patch(color="C0", alpha=0.2)] + handles
    labels = ["Measurements mean", "Measurements 1 SD"] + labels
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), fontsize=fontsize, frameon=False,
               handlelength=1.2, handletextpad=0.5, columnspacing=0.8)   # tighter, so the larger text fits

    # Make the plots not overlap, and leave room at the top for the legend
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    # Save before plt.show(), because after you close the window the figure is empty
    fig.savefig("VM_distributions.png", dpi=300)
    plt.show()


def valid_samples(signal, bp_peaks, fs):
    """
        signal : the measured blood pressure (numpy array) \n
        bp_peaks : sample numbers of the measured systolic peaks (numpy array) \n
        fs : sampling frequency [Hz] \n

        This function returns a True/False array with one value per sample:
        True = the sample can be compared, False = leave it out so that we don't compare the model with
               a flat line during a Finapres calibration.

        Left out are:
          - the samples before the first peak and after the last peak
          - every beat interval that spans a Finapres calibration. During a
            calibration the curve goes flat for a few seconds.
            The rule for this is in normal_beats (preprocessing.py): the pressure
            stays within 2 mmHg for 0.4 s, or the curve is a straight line for
            0.45 s, somewhere inside the interval.
            (The old rule, "longer than 1.5x the beats around it", also flagged
            the quick drop in heart rate in phase IV of the Valsalva manoeuvre.)
            Change the rule in normal_beats, and it changes everywhere.
    """
    n = len(signal)
    valid = np.zeros(n, dtype=bool)   # start with every sample set to False (not used)

    # Go through the beats one by one. For each beat:
    #   a  = sample of this peak
    #   b  = sample of the next peak
    #   ok = True if the interval is a normal beat, False if it spans a calibration
    # Then set all samples from a up to b to ok
    for a, b, ok in zip(bp_peaks[:-1], bp_peaks[1:], normal_beats(signal, bp_peaks, fs)):
        valid[a:b] = ok

    return valid


def compare(measured, model, valid):
    """
        measured : measured pressure (numpy array) \n
        model : model pressure on the same time axis as measured (numpy array) \n
        valid : True/False array from valid_samples \n

        Compares the two signals, using only the samples where valid is True.

        Returns: \n
        r : Pearson correlation, between -1 and 1. It shows if the two curves
            rise and fall at the same times (1 = perfectly together,
            0 = no relation, -1 = opposite). It does NOT look at the level:
            a model that is 20 mmHg too high everywhere can still get r = 1. \n
        rmse : Root Mean Square Error [mmHg], the typical size of the difference
            between model and measurement. This DOES show if the level is wrong.
    """
    # measured[valid] keeps only the samples where valid is True.
    # np.corrcoef gives a 2x2 table of correlations; [0, 1] is the one between
    # the two signals (the others are each signal with itself, which is always 1)
    r = np.corrcoef(measured[valid], model[valid])[0, 1]

    # RMSE: take the difference at each sample, square it (so negative and
    # positive differences don't cancel), take the mean, and the square root
    # to get back to mmHg
    rmse = np.sqrt(np.mean((measured[valid] - model[valid]) ** 2))

    return r, rmse


def map_curve(signal, peaks, t, fs, window=1, check_calibration=True):
    """
        signal : blood pressure (numpy array) \n
        peaks : sample numbers of the systolic peaks (numpy array) \n
        t : time axis of the signal [s] (numpy array) \n
        fs : sampling frequency [Hz] \n
        window : number of beats to average over (beat_averge), 1 = no averaging \n
        check_calibration : False for the model (see normal_beats in preprocessing.py) \n

        Calculates the MAP of each beat (mean_artial_pressure) and turns it into
        a curve with one value per sample.

        Why: the model and the measurement have a different number of beats, at
        different times, so their MAP lists can't be paired value by value.
        np.interp draws a straight line between the MAP values of neighbouring
        beats and reads off the value at every time in t. Then the model and the
        measurement both have one MAP value per sample, and sample k of both
        belongs to the same time.

        Returns the MAP curve [mmHg], with the same length as t.
    """
    # One MAP value per beat, and the sample where each beat ends
    map_beat, beat_end = mean_artial_pressure(signal, peaks, fs, check_calibration)
    map_beat = beat_averge(window, map_beat)       # average over `window` beats

    # t[beat_end] is the time of each MAP value
    return np.interp(t, t[beat_end], map_beat)


def heart_rate_curve(signal, peaks, t, fs, window=1, check_calibration=True):
    """
        signal : blood pressure (numpy array) \n
        peaks : sample numbers of the systolic peaks (numpy array) \n
        t : time axis of the signal [s] (numpy array) \n
        fs : sampling frequency [Hz] \n
        window : number of beats to average over (beat_averge), 1 = no averaging \n
        check_calibration : False for the model (see normal_beats in preprocessing.py) \n

        The heart rate of each beat (60 / time between two peaks), turned into a
        curve with one value per sample, the same way as map_curve.
        Beats that span a Finapres calibration are skipped (normal_beats).

        Returns the heart rate curve [bpm], with the same length as t.
    """
    normal = normal_beats(signal, peaks, fs, check_calibration)
    rr = np.diff(peaks)[normal] / fs              # time per beat [s]
    beat_end = peaks[1:][normal]                  # each beat ends at the next peak
    hr = beat_averge(window, 60 / rr)             # average over `window` beats
    return np.interp(t, t[beat_end], hr)


def model_heart_rate_curve(beat_start, T_beat, t, window=1):
    """
        beat_start : start time of each model beat [s] (numpy array) \n
        T_beat : length of each model beat [s], set by NEUROCONTROL (numpy array) \n
        t : time axis [s] (model time, starting at 0) \n
        window : number of beats to average over (beat_averge), 1 = no averaging \n

        The heart rate of the model straight from NEUROCONTROL (60 / T of each
        beat), turned into a curve with one value per sample, placed at the end
        of each beat, the same as heart_rate_curve does for the measurement.
    """
    hr = beat_averge(window, 60 / T_beat)
    return np.interp(t, beat_start + T_beat, hr)


def pulse_pressure_curve(signal, peaks, t, fs, window=1, check_calibration=True):
    """
        signal : blood pressure (numpy array) \n
        peaks : sample numbers of the systolic peaks (numpy array) \n
        t : time axis of the signal [s] (numpy array) \n
        fs : sampling frequency [Hz] \n
        window : number of beats to average over (beat_averge), 1 = no averaging \n
        check_calibration : False for the model (see normal_beats in preprocessing.py) \n

        The pulse pressure of each beat (pulse_pressure in preprocessing.py),
        turned into a curve with one value per sample, the same way as map_curve.

        Returns the pulse pressure curve [mmHg], with the same length as t.
    """
    pp_beat, beat_end = pulse_pressure(signal, peaks, fs, check_calibration)
    pp_beat = beat_averge(window, pp_beat)         # average over `window` beats
    return np.interp(t, t[beat_end], pp_beat)


def phase_correlation(measured, model, valid, t, fs):
    """
        measured : MAP, HR or PP curve of the measurement, one value per sample \n
        model : the same curve of the model, on the same time axis \n
        valid : True/False array from valid_samples \n
        t : the time axis of both (model time: the strain starts at VM_START) \n
        fs : sampling frequency [Hz] \n

        For each Valsalva phase (valsalva_phases): takes the first derivative
        (the change per second) of both curves during that phase, and the
        Pearson correlation between them (compare). So r shows if the model
        rises and falls at the same moments as the measurement in that phase.

        Returns a dictionary {"I": r, "II": r, "III": r, "IV": r}.
        r is NaN if the phase is not (completely) inside the recording, or if
        more than half of it is a Finapres calibration.
    """
    r = {}
    for phase, start, end in valsalva_phases(VM_START):
        # t starts at t[0], not at 0, so the sample of time T is (T - t[0]) * fs
        a = int(round((start - t[0]) * fs))     # first sample of the phase
        b = int(round((end - t[0]) * fs))       # first sample after the phase
        if a < 0 or b > len(t) or valid[a:b].mean() < 0.5:
            r[phase] = np.nan
            continue
        d_measured = np.gradient(measured[a:b], 1 / fs)    # [unit/s]
        d_model = np.gradient(model[a:b], 1 / fs)
        r[phase], _ = compare(d_measured, d_model, valid[a:b])
    return r


def compare_all_subjects(pa_model, fs, adc_finapres, beat_start, T_beat):
    """
        pa_model : sampled model pressure [mmHg] (numpy array) \n
        fs : sampling frequency [Hz] \n
        adc_finapres : Finapres conversion [mmHg/V] \n
        beat_start : start time of each model beat [s] (from run_greene_model) \n
        T_beat : length of each model beat [s], set by NEUROCONTROL. The model
                 heart rate is taken from this (model_heart_rate_curve) \n

        Compares the model with every measurement file in DataFolder:
          1. shift the measurement so it starts at VM_START, like in the model, and cut both to the time both cover
          2. find the valid samples (no calibrations)
          3. compare the blood pressure curves with compare()
          4. compare the MAP, PP and HR curves with compare()
          5. correlate the changes of MAP, HR and PP in each Valsalva phase (phase_correlation)

        Returns: \n
        table : a table (pandas DataFrame) with one row per subject and the
                columns: heart_rate, r, rmse, r_map, rmse_map, r_pp, rmse_pp,
                r_hr, rmse_hr, used_percent.
                Use table.mean() and table.std() to get the mean and standard
                deviation over all subjects. \n
        phase_table : one row per subject, with the Pearson r between the
                changes (first derivative) of measurement and model during
                each Valsalva phase: r_dMAP_I ... r_dMAP_IV, r_dHR_I ...,
                r_dPP_I ... (see phase_correlation) \n
        curves : a dictionary with the curves of each subject, so they can be
                 plotted later without calculating them again, e.g.
                 curves["subj 2.1"]["t"] is the time axis of subj 2.1 (model
                 time: the strain starts at VM_START for every subject).
                 The keys inside are: t, bp, pa, map_measurement, map_model,
                 hr_measurement, hr_model, pp_measurement, pp_model, valid
    """
    # The model is the same for every subject, so find its peaks only once
    model_peaks, _, _ = systolic_blood_peaks(pa_model, fs, check_calibration=False)

    results = []    # one dictionary of numbers per subject, turned into a table at the end
    phase_results = []    # the same, for the correlations per Valsalva phase
    curves = {}     # the curves of each subject, for plotting

    for file in data_files():
        # Short name used as the row label and the key in curves.
        # rsplit cuts the name at the last dot: "subj 2.1.0211_Export" -> "subj 2.1"
        name = file.stem.rsplit(".", 1)[0]

        # --- Load the measurement and find its peaks (once) ---
        df = load_data(file.name, fs)
        bp = df["Sys BP"].to_numpy() * adc_finapres          # [V] -> [mmHg]
        bp_peaks, rr, _ = systolic_blood_peaks(bp, fs)

        # Where the strain starts in this recording [s]. VM_START if the file has none yet
        vm_start = read_vm_start(df, VM_START)

        # --- Same time axis, lined up at the strain ---
        # The strain starts at VM_START in the model, but at vm_start in this
        # recording. Shift the recording so both strains start at the same sample.
        # shift > 0: the strain came later than in the model -> skip the first
        #            `shift` samples of the recording
        # shift < 0: the strain came earlier -> skip the first samples of the model
        shift = int(round((vm_start - VM_START) * fs))
        i0 = max(0, shift)           # first sample used of the recording
        j0 = max(0, -shift)          # first sample used of the model

        # Only the time that both cover can be compared, so cut both to the shorter one.
        # These are copies (_cut), so the full model is still there for the next subject
        n = min(len(bp) - i0, len(pa_model) - j0)
        bp_cut = bp[i0:i0 + n]
        pa_cut = pa_model[j0:j0 + n]

        # Time axis of the model: the strain is at VM_START for every subject,
        # so all subjects and the model can be plotted on the same axis
        t = (np.arange(n) + j0) / fs

        # Keep only the peaks inside the cut part, counted from its first sample.
        # Then t[...] can never point past the end of t
        bp_peaks_cut = bp_peaks[(bp_peaks >= i0) & (bp_peaks < i0 + n)] - i0
        model_peaks_cut = model_peaks[(model_peaks >= j0) & (model_peaks < j0 + n)] - j0

        # --- Compare the blood pressure curves ---
        valid = valid_samples(bp_cut, bp_peaks_cut, fs)
        r, rmse = compare(bp_cut, pa_cut, valid)

        # --- Compare MAP ---
        # Same function and the same valid samples as for the blood pressure curves
        map_measurement = map_curve(bp_cut, bp_peaks_cut, t, fs)
        map_model = map_curve(pa_cut, model_peaks_cut, t, fs, check_calibration=False)
        r_map, rmse_map = compare(map_measurement, map_model, valid)

        # --- Compare pulse pressure ---
        pp_measurement = pulse_pressure_curve(bp_cut, bp_peaks_cut, t, fs)
        pp_model = pulse_pressure_curve(pa_cut, model_peaks_cut, t, fs, check_calibration=False)
        r_pp, rmse_pp = compare(pp_measurement, pp_model, valid)

        # --- Compare heart rate ---
        hr_measurement = heart_rate_curve(bp_cut, bp_peaks_cut, t, fs)
        hr_model = model_heart_rate_curve(beat_start, T_beat, t)
        r_hr, rmse_hr = compare(hr_measurement, hr_model, valid)

        # --- Changes (first derivative) of MAP, HR and PP in each Valsalva phase ---
        # One row of phase_table: r_dMAP_I, r_dMAP_II, ..., r_dPP_IV
        # The curves are averaged over PHASE_WINDOW beats first: without it the
        # derivative jumps from beat to beat, and with more beats (BEAT_WINDOW)
        # the window is longer than phase I and III (3 s)
        phase_row = {"subject": name}
        for label, curve in [("MAP", map_curve), ("HR", heart_rate_curve), ("PP", pulse_pressure_curve)]:
            measured = curve(bp_cut, bp_peaks_cut, t, fs, PHASE_WINDOW)
            if label == "HR":
                model = model_heart_rate_curve(beat_start, T_beat, t, PHASE_WINDOW)
            else:
                model = curve(pa_cut, model_peaks_cut, t, fs, PHASE_WINDOW, check_calibration=False)
            for phase, r_phase in phase_correlation(measured, model, valid, t, fs).items():
                phase_row[f"r_d{label}_{phase}"] = r_phase
        phase_results.append(phase_row)

        # --- Save the numbers of this subject (one row of the table) ---
        results.append({
            "subject": name,
            "heart_rate": (60 / rr).mean(),     # mean heart rate of the whole measurement [bpm]
            "r": r,
            "rmse": rmse,
            "r_map": r_map,
            "rmse_map": rmse_map,
            "r_pp": r_pp,
            "rmse_pp": rmse_pp,
            "r_hr": r_hr,
            "rmse_hr": rmse_hr,
            # valid.mean() is the fraction of True values, so x100 gives the percentage used
            "used_percent": 100 * valid.mean(),
        })

        # --- Save the curves of this subject, for the plot ---
        curves[name] = {
            "t": t,
            "bp": bp_cut,
            "pa": pa_cut,
            # The plotted MAP and HR are averaged over BEAT_WINDOW beats, the same
            # as in preprocessing.py. The comparison above uses the un-averaged MAP
            "map_measurement": map_curve(bp_cut, bp_peaks_cut, t, fs, BEAT_WINDOW),
            "map_model": map_curve(pa_cut, model_peaks_cut, t, fs, BEAT_WINDOW, check_calibration=False),
            "hr_measurement": heart_rate_curve(bp_cut, bp_peaks_cut, t, fs, BEAT_WINDOW),
            "hr_model": model_heart_rate_curve(beat_start, T_beat, t, BEAT_WINDOW),
            "pp_measurement": pulse_pressure_curve(bp_cut, bp_peaks_cut, t, fs, BEAT_WINDOW),
            "pp_model": pulse_pressure_curve(pa_cut, model_peaks_cut, t, fs, BEAT_WINDOW, check_calibration=False),
            "valid": valid,
        }

    # Turn the list of dictionaries into a table: one row per subject, and the
    # dictionary keys become the column names. set_index makes the subject name
    # the row label, so mean() and std() only use the number columns
    table = pd.DataFrame(results).set_index("subject")
    phase_table = pd.DataFrame(phase_results).set_index("subject")
    return table, phase_table, curves


def per_subject(table):
    """
        table : the table from compare_all_subjects, one row per measurement \n

        Groups the measurements of each person: "subj 2.1" ... "subj 2.4" all
        belong to "subj 2".

        Returns: \n
        mean : one row per person, the mean of their measurements \n
        std : one row per person, the standard deviation of their measurements
              (how much the same person varies from measurement to measurement)
    """
    # Cut the name at the last dot: "subj 2.1" -> "subj 2"
    person = table.index.str.rsplit(".", n=1).str[0]
    groups = table.groupby(person)
    return groups.mean(), groups.std()


# Time [s] where the strain (the Valsalva manoeuvre) starts
VM_START = 60

# Typical length of each phase [s] for a 15 s strain (I + II = the strain)
PHASE_DURATIONS = {"I": 3, "II": 12, "III": 2, "IV": 30}

# Number of beats MAP, HR and PP are averaged over before their derivative is
# taken in phase_correlation (the plots use BEAT_WINDOW from preprocessing.py)
PHASE_WINDOW = 3


def valsalva_phases(start, durations=PHASE_DURATIONS):
    """
        start : time [s] where the strain starts \n
        durations : length [s] of each phase, in order \n

        Returns a list of (name, start [s], end [s]), one per phase.
        Each phase starts where the one before it ended.
    """
    phases = []
    t = start
    for name, duration in durations.items():
        phases.append((name, t, t + duration))
        t += duration
    return phases


def plot_subject(c, vm_start=VM_START, fontsize=13, figsize=(7, 13)):
    """
        c : the curves of this subject, e.g. curves["subj 2.1"] from compare_all_subjects \n
        vm_start : time [s] where the strain starts, used to draw the Valsalva phases \n
        fontsize : size of all the text in the figure \n
        figsize : (width, height) of the figure [inches] \n

        Four plots above each other with a shared time axis:
        (a): the blood pressure curves, to see the shape of the beats.
        (b): the MAP with its own y-axis, so its slow changes are visible
             (in the top plot they would look flat next to the big pulses).
        (c): the heart rate.
        (d): the pulse pressure (systolic minus diastolic of each beat).
        The samples that were left out (calibrations) are shaded in all four.
        One legend for the whole figure sits above plot (a).
    """
    # sharex=True: zooming in one plot zooms in all four
    # figsize = (width, height) of the figure in inches
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, sharex=True, figsize=figsize)
    linewidth = 0.5
    linewidth_bottom = 2
    ax1.set_xlim((40, 120))
    phases = valsalva_phases(vm_start) 

    #ax1.plot(c["t"], c["bp"], linewidth=linewidth, label="Measurement")
    ax1.plot(c["t"], c["pa"], linewidth=linewidth, label="Model", color="tab:red")
    ax1.set_ylabel("BP [mmHg]", fontsize=fontsize)
    ax1.set_title("(a)", fontsize=fontsize)

    #ax2.plot(c["t"], c["map_measurement"], linewidth=linewidth_bottom)
    ax2.plot(c["t"], c["map_model"], linewidth=linewidth_bottom, color="tab:red")
    ax2.set_ylabel("MAP [mmHg]", fontsize=fontsize)
    ax2.set_title("(b)", fontsize=fontsize)

    #ax3.plot(c["t"], c["hr_measurement"], linewidth=linewidth_bottom)
    ax3.plot(c["t"], c["hr_model"], linewidth=linewidth_bottom, color="tab:red")
    ax3.set_ylabel("HR [bpm]", fontsize=fontsize)
    ax3.set_ylim((40, 140))
    ax3.set_title("(c)", fontsize=fontsize)

    #ax4.plot(c["t"], c["pp_measurement"], linewidth=linewidth_bottom)
    ax4.plot(c["t"], c["pp_model"], linewidth=linewidth_bottom, color="tab:red")
    ax4.set_ylabel("PP [mmHg]", fontsize=fontsize)
    ax4.set_xlabel("Time [s]", fontsize=fontsize)
    ax4.set_title("(d)", fontsize=fontsize)

    for ax in (ax1, ax2, ax3, ax4):
        # Grey areas where valid is False (~ means "not"): the samples left out.
        # transform=get_xaxis_transform() makes the grey area go from the bottom
        # (0) to the top (1) of each plot, whatever the y-values are
        #ax.fill_between(c["t"], 0, 1, where=~c["valid"], color="r", alpha=0.3,
                       # transform=ax.get_xaxis_transform(), label="Calibration")

        # One lightly coloured band per Valsalva phase, full height of the plot
        for i, (label, start, end) in enumerate(phases):
            ax.axvspan(start, end, color=f"C{i + 2}", alpha=0.15, linewidth=0)

        # The numbers on the axes, same size as the rest
        ax.tick_params(labelsize=fontsize)

    # Write I, II, III, IV centred in each band, near the top of plot (a).
    # get_xaxis_transform(): x in seconds, y from 0 (bottom) to 1 (top)
    for label, start, end in phases:
        ax1.text((start + end) / 2, 0.97, label, transform=ax1.get_xaxis_transform(),
                 ha="center", va="top", fontsize=fontsize, fontweight="bold")

    # One legend for the whole figure, above the top plot.
    # The labels are taken from ax1 (Measurement, Model, Calibration), the
    # colours are the same in all three plots
    handles, labels = ax1.get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc="upper center", ncol=len(labels),
                        fontsize=fontsize, frameon=False)
    # Draw the lines in the legend as thick as the bottom plots, so they are easy to see
    for line in legend.get_lines():
        line.set_linewidth(linewidth_bottom)

    # Make the plots not overlap, and leave room at the top for the legend
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    # plt.show() waits here until you close the figure window
    fig.savefig("VM_Model_messure.png", dpi=300)
    plt.show()
    


def plot_model_pressures(t, pa, fs, beat_start, vm_start=VM_START, n_show=2,
                         fontsize=13, figsize=(7, 10)):
    """
        t : time axis of the sampled model [s] (from sample()) \n
        pa : aortic root pressure of the model [mmHg], sampled on t \n
        fs : sampling frequency [Hz] \n
        beat_start : start time of each model beat [s] (from run_greene_model) \n
        vm_start : time [s] where the strain starts \n
        n_show : number of beats in plot (a) \n
        fontsize : size of all the text in the figure \n
        figsize : (width, height) of the figure [inches] \n

        Two plots above each other, the model only:
        (a): the aortic pressure (PA) of the model over n_show beats at rest, the
             last beats that end before the deep inhale (3 s before the strain).
             The time axis starts at the first of these beats.
        (b): the aortic pressure (PA) through the whole Valsalva manoeuvre, with the
             Valsalva phases. The beats shown in (a) are shaded grey.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize)
    linewidth = 0.5
    linewidth_bottom = 2
    phases = valsalva_phases(vm_start)

    # --- (a) A few beats at rest ---
    # The last beat that ends 5 s before the strain, and the n_show - 1 beats before it.
    # 5 s, because the deep inhale starts 3 s before the strain (ITP in model_simulation.py)
    beat_end = beat_start[1:]                                  # each beat ends where the next starts
    last = np.where(beat_end <= vm_start - 5)[0][-1]
    t0, t1 = beat_start[last - n_show + 1], beat_end[last]
    shown = (t >= t0) & (t <= t1)

    ax1.plot(t[shown] - t0, pa[shown], linewidth=linewidth_bottom, color="tab:red", label="Aortic pressure (PA)")
    ax1.set_xlim(0, t1 - t0)
    ax1.set_ylabel("BP [mmHg]", fontsize=fontsize)
    ax1.set_xlabel("Time [s]", fontsize=fontsize)
    ax1.set_title("(a)", fontsize=fontsize, fontweight="bold")

    # --- (b) The whole Valsalva manoeuvre ---
    ax2.plot(t, pa, linewidth=linewidth, color="tab:red")
    ax2.set_xlim((40, 120))
    ax2.set_ylabel("BP [mmHg]", fontsize=fontsize)
    ax2.set_xlabel("Time [s]", fontsize=fontsize)
    ax2.set_title("(b)", fontsize=fontsize, fontweight="bold")

    # One lightly coloured band per Valsalva phase (the same colours as in plot_subject),
    # with I, II, III, IV centred in each band near the top
    for i, (label, start, end) in enumerate(phases):
        ax2.axvspan(start, end, color=f"C{i + 2}", alpha=0.15, linewidth=0)
        ax2.text((start + end) / 2, 0.97, label, transform=ax2.get_xaxis_transform(),
                 ha="center", va="top", fontsize=fontsize, fontweight="bold")

    # The beats shown in (a), so you can see where they come from
    ax2.axvspan(t0, t1, color="grey", alpha=0.3, linewidth=0)

    for ax in (ax1, ax2):
        ax.tick_params(labelsize=fontsize)

    # One legend for the whole figure, above plot (a) (like plot_subject).
    # The line in (b) has the same colour as in (a), so one entry is enough
    handles, labels = ax1.get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc="upper center", ncol=len(labels),
                        fontsize=fontsize, frameon=False)
    for line in legend.get_lines():
        line.set_linewidth(linewidth_bottom)

    # Make the plots not overlap, and leave room at the top for the legend
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    # Save before plt.show(), because after you close the window the figure is empty
    fig.savefig("VM_model_pressures.png", dpi=300)
    plt.show()



"""
Run the file: the model is simulated once and compared with all subjects, and
a table with the results is printed. Then you choose a subject in the terminal
to see its plot. Close the figure window to choose a new subject, or type q to quit.
"""
if __name__ == "__main__":
    # This part only runs when you run this file directly

    fs = 100              # sampling frequency of the measurements [Hz]
    adc_finapres = 100    # Finapres conversion: 1 V in the file = 100 mmHg

    # --- Simulate the model ---
    # The number of cycles is set in model_simulation.py.
    # The model is the same for every subject, so it only runs once
    print("Running the model...")
    t_model, pa_model, pb_model, beat_start, T_beat = run_greene_model()

    # The model aortic pressure (PA) at rest, and through the whole Valsalva manoeuvre.
    # Sampled at 1000 Hz for this figure only, so the sharp systolic peaks are
    # not cut off (at 100 Hz they look jagged)
    fs_figure = 1000
    t_figure, pa_figure = sample(t_model, pa_model, fs_figure)
    plot_model_pressures(t_figure, pa_figure, fs_figure, beat_start)

    # Which model pressure is compared with the measurement (blood pressure, MAP and PP).
    # "PA" = aortic root pressure, "PB" = pressure after Rb (what RB measures).
    # The heart rate comes from T_beat, so it is the same for both
    MODEL_PRESSURE = "PA"
    p_model = pb_model if MODEL_PRESSURE == "PB" else pa_model
    print(f"Comparing the measurements with {MODEL_PRESSURE}")
    _, pa_model = sample(t_model, p_model, fs)       # same time steps as the measurement
    
    table, phase_table, curves = compare_all_subjects(pa_model, fs, adc_finapres, beat_start, T_beat)

    # --- One line per person, from their four measurements ---
    subject_mean, subject_std = per_subject(table)

    plot_distributions(curves)

    while True:
        # Let the user choose a measurement file. None means they typed q
        file = choose_subject()
        if file is None:
            break

        # Look up the chosen subject (nothing is calculated again).
        # Same short name as used in compare_all_subjects: "subj 2.1"
        name = file.stem.rsplit(".", 1)[0]
        print(f"\n{name}:")
        print(table.loc[name].round(2))        # this subject's row in the table

        # Close the figure window to choose a new subject
        plot_subject(curves[name])

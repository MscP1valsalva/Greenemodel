"""
preprocessing.py

Loads and cleans the measurements in DataFolder, and finds the heartbeats.

Each measurement file (*_Export.xls, tab-separated, or *_Export.csv, comma-separated) contains these columns, sampled at 100 Hz in our experiment:
    Time   : time [s]
    ECG I  : ECG lead I [V]
    ECG II : ECG lead II [V]
    Sys BP : the continuous blood pressure curve from the Finapres [V] - From iWorks this is volts and the ADC conversion is 100 mmHg/V.
                                                                         Confirmed by Noemi ;)
    VM_start : (added by us) time [s] where the strain starts, only in the first
               data row. Separated from the other columns with a TAB, not spaces.

Functions in this file:
    load_data             - load one measurement file
    load_all_subjects     - load every measurement file in DataFolder
    read_vm_start         - the time where the strain starts, from the VM_start column
    ecg_processing        - filter an ECG signal with a butterworth filter
    normal_beats          - which beat intervals are normal, and which span a Finapres calibration
    systolic_blood_peaks  - find the heartbeats (systolic peaks) in a blood pressure curve
    mean_artial_pressure  - the mean arterial pressure (MAP) of each heartbeat
    pulse_pressure        - the pulse pressure (systolic minus diastolic) of each heartbeat
    beat_averge           - moving average over a number of beats (e.g. 5), to smooth heart rate or MAP
    choose_subject        - let you choose a measurement file in the terminal

Run this file directly to choose a subject and plot its ECG and blood pressure.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

# The folder with the measurement files. It lies next to this file:
#   DataProcessing/
#       preprocessing.py   <- this file  (Path(__file__))
#       DataFolder/        <- the data   (.parent / "DataFolder")
# Building the path from this file's location means the code works no matter
# which folder you run it from.
DATA_DIR = Path(__file__).resolve().parent / "DataFolder" # this is just a way for us to run the code independenly
                                                          # so we dont have to change the path everytime a different person tries to run it

# Number of beats that heart rate and MAP are averaged over in the plots.
# preprocessing.py and model_validation.py both use this, so change it only here
BEAT_WINDOW = 3

# The measurement files in DataFolder: the old *_Export.xls files and the newer *_Export.csv files
DATA_PATTERNS = ("*_Export.xls", "*_Export.csv")


def data_files(folder=DATA_DIR):
    """
        Returns every measurement file in folder (both .xls and .csv), sorted by name.
        Used everywhere the code needs the list of subjects.
    """
    return sorted(f for pattern in DATA_PATTERNS for f in folder.glob(pattern))


def load_data(file_name, fs):
    """
        file_name : name of the file in DataFolder, e.g. "subj 1.1.0211_Export.xls"
                    or "subj 1.1.0313_Export.csv" (string) \n
        fs : sampling frequency of the recording [Hz] (float) \n

        Loads one measurement file and returns it as a pandas DataFrame:
        Basically a matlab table (a table with one column per signal and one row per sample).

        The .xls files are NOT real Excel files: they are plain text where the
        columns are separated by tabs. That is why they are read with
        read_csv(sep="\t") and not read_excel. Looove data formatting (shout out Hans) :-)
        The .csv files are plain text where the columns are separated by commas.

        One file can hold several recordings after each other. Each recording
        starts with its own header line ("Time  ECG I  ECG II ...") and its Time
        column starts again at 0. Also the reason why we dont use the time of the data. It is just plain useless. 
        
        This function removes those extra header lines and joins all recordings into one long 
        signal with one continuous time axis. This can then be used to figure out the total length of the 
        mesurement with len(T) and the sample rate. 
    """
    # Read the text file: tabs between the columns in .xls, commas in .csv.
    # The first line becomes the column names, e.g. (Time	ECG I	ECG II	Sys BP	Dia BP)
    sep = "," if str(file_name).lower().endswith(".csv") else "\t"
    df = pd.read_csv(DATA_DIR / file_name, sep=sep)

    # The extra header lines inside the file end up as rows where the "Time"
    # column contains the text "Time". Keep only the rows that are NOT such a
    # header, and turn all values into numbers (they were read as text).
    # astype(str) so this also works when Time was already read as numbers (no extra headers)
    df = df[df["Time"].astype(str) != "Time"].astype(float)

    # After removing rows, the row numbers have holes in them (0, 1, 2, 5, 6, ...).
    # reset_index numbers the rows again from 0 without holes
    df = df.reset_index(drop=True)

    # Make one continuous time axis: row number / sampling frequency.
    # Row 0 -> 0 s, row 1 -> 0.01 s, row 100 -> 1 s (at fs = 100 Hz).
    # This replaces the original Time column, which starts at 0 for every recording
    df["Time"] = df.index / fs
    return df # this is our matlab lookalike dataset for a single subject.


def read_vm_start(df, default):
    """
        df : one measurement, from load_data \n
        default : time [s] to use if the file has no VM_start yet \n

        Returns the time [s] where the strain (Valsalva manoeuvre) starts.

        It is written by hand in the VM_start column of the file, in the first
        data row only (the other rows of that column are empty, NaN).
        Files without the column, or with an empty value, give `default`, so the
        code keeps working while not all files have it yet.
    """
    if "VM_start" not in df:
        return default
    # dropna() removes the empty rows, so only the written value is left
    values = df["VM_start"].dropna()
    if len(values) == 0:
        return default
    return float(values.iloc[0])


def load_all_subjects(fs):
    """
        fs : sampling frequency of the recordings [Hz] (float) \n 
        This function requiers that all mesuremnts have the same sampling freqency

        Loads every *_Export.xls and *_Export.csv file in DataFolder (data_files).
        Returns a dictionary where the key is the subject name and the value is
        its DataFrame, e.g. {"subj 1.1.0211_Export": DataFrame, ...}
        Dictionary are just the file path name and the corresponding dataFrame. 
    """
    subjects = {} # dictionary placeholder

    # glob finds all files whose name matches the pattern so just looks for ending with "Expoer.xls" and the sort just sorts it.
    for file in data_files():
        # file.stem is the file name without ".xls", file.name is with it
        subjects[file.stem] = load_data(file.name, fs)

    return subjects


def ecg_processing(signal, fs):
    """
        signal : ECG signal (numpy array) \n
        fs : sampling frequency of the recording [Hz] (float) \n

        Filters the ECG with a band-pass filter that keeps 0.5 - 40 Hz:
          - below 0.5 Hz: removes baseline wander (the slow drifting up and down,
            for example from breathing or movement)
          - above 40 Hz: removes high-frequency noise
        The heartbeat itself lies between these, so it is kept.

        Returns the filtered ECG signal.
    """
    # The frequencies to keep [Hz]
    lowcut = 0.5
    highcut = 40.0

    # butter() wants the frequencies as a fraction of the Nyquist frequency.
    # The Nyquist frequency is half the sampling frequency (50 Hz at fs = 100 Hz),
    # and is the highest frequency that can be seen in a signal sampled at fs
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist

    # Design a 4th order Butterworth band-pass filter.
    # b and a are the filter coefficients that describe the filter
    b, a = butter(4, [low, high], btype="band")

    # Apply the filter. filtfilt runs the filter forwards and then backwards,
    # so the filtered signal is not shifted in time compared to the original
    filtered_signal = filtfilt(b, a, signal)
    return filtered_signal


def normal_beats(signal, peaks, fs, check_calibration=True):
    """
        signal : blood pressure signal (numpy array) \n
        peaks : sample numbers of the systolic peaks (numpy array) \n
        fs : sampling frequency of the recording [Hz] (float) \n
        check_calibration : True for a Finapres measurement. False for the model:
                            it has no calibrations, and its curve has no noise, so
                            the straight-line rule below would flag almost every
                            model beat. With False every interval counts as normal \n

        Finds out which beat intervals are normal heartbeats and which ones span
        a Finapres calibration.

        During a calibration the Finapres holds the curve flat for a few seconds,
        often in a few steps. A beating heart never does that, so an interval
        spans a calibration if somewhere inside it:
          1. the pressure stays within 2 mmHg for 0.4 s (flat), or
          2. the curve is a straight line for 0.45 s (flat or a ramp, e.g. the
             drawn-in lines in subj 3.3 around 71-73 s). A heartbeat always bends.

        Why 0.4 s and not 0.5 s: between two calibration steps the curve jumps,
        and systolic_blood_peaks sometimes counts that jump as a beat. That cuts
        the calibration into pieces that are only 0.4-0.5 s flat.
        Tested on all recordings: 0.3 s / 1.5 mmHg already flags real beats with
        a slow diastole (subj 1.2-1.4), and the most straight real beat is
        0.41 s (subj 1.4 at 115 s), so the margins are small.

        (The old rule, "longer than 1.5x the beats around it", also flagged the
        quick drop in heart rate in phase IV of the Valsalva manoeuvre.)

        This rule is used by systolic_blood_peaks, mean_artial_pressure,
        pulse_pressure and valid_samples / heart_rate_curve (in
        model_validation.py), so change the numbers only here.

        Returns a True/False array with one value per interval (one shorter
        than peaks): True = normal beat, False = spans a calibration.
    """
    if not check_calibration:
        return np.ones(max(len(peaks) - 1, 0), dtype=bool)   # every interval is a normal beat

    flat_time = 0.4        # [s]
    flat_range = 2.0       # [mmHg]
    straight_time = 0.45   # [s]    a straight line this long is no heartbeat
    straight_tol = 0.3     # [mmHg] how much the curve may bend per sample and still count as straight

    def windows_inside(found, length):
        # found[k] = True if the window of `length` samples ending at k is suspicious.
        # count[k] = number of suspicious windows ending before sample k, so the
        # number inside an interval a..b is count[b] - count[a + length]
        # (windows that lie completely inside it)
        count = np.concatenate([[0], np.cumsum(found)])
        normal = []
        for a, b in zip(peaks[:-1], peaks[1:]):
            if b > a + length:
                normal.append(count[b] - count[a + length] == 0)
            else:
                normal.append(True)       # too short to hold a whole window
        return np.array(normal, dtype=bool)

    # Rule 1, flat: highest minus lowest value of the last n samples < flat_range
    n = int(flat_time * fs)
    s = pd.Series(signal)
    flat = ((s.rolling(n).max() - s.rolling(n).min()) < flat_range).to_numpy()

    # Rule 2, straight line: np.diff(signal, 2) is ~0 on a straight line.
    # True where the last m samples were all straight
    m = int(straight_time * fs)
    bend = np.abs(np.diff(signal, 2))
    straight_sample = np.concatenate([[False], bend < straight_tol, [False]])
    straight = (pd.Series(straight_sample).rolling(m).min() == 1).to_numpy()

    return windows_inside(flat, n) & windows_inside(straight, m)


def systolic_blood_peaks(signal, fs, check_calibration=True):
    """
        signal : blood pressure signal (numpy array) \n
        fs : sampling frequency of the recording [Hz] (float) \n
        check_calibration : False for the model (see normal_beats) \n

        Finds the systolic peaks (the top of each heartbeat) in a blood pressure curve.

        Returns: \n
        peaks : the sample number (index) of each peak. Use t[peaks] to get the
                times and signal[peaks] to get the systolic pressures \n
        rr : time between beats [s], with the gaps from Finapres calibrations removed
    """
    # --- Step 1: how big is the pulse around each sample? ---
    # The pulse (difference between the top and bottom of a beat) changes a lot
    # during a recording, e.g. from 20 to 150 mmHg during a Valsalva manoeuvre.
    # So instead of one size for the whole recording, measure it locally:
    # for every sample, take the highest minus the lowest value within a
    # 4 second window around it.
    s = pd.Series(signal)   # pandas Series, so we can use .rolling()
    n = int(4 * fs)         # 4 seconds in samples
    rolling_max = s.rolling(n, center=True, min_periods=1).max()
    rolling_min = s.rolling(n, center=True, min_periods=1).min()
    local_pulse = (rolling_max - rolling_min).to_numpy()

    # --- Step 2: find all candidate peaks ---
    # distance: two peaks must be at least 0.4 s apart. That allows heart rates
    #           up to 150 bpm (60 / 0.4) and stops small bumps right after a real
    #           peak from being counted as a new beat.
    # prominence=0: find every peak, but also calculate its "prominence", which
    #           is how much the peak stands out above the signal around it.
    #           We use it in step 3.
    peaks, props = find_peaks(signal, distance=int(0.4 * fs), prominence=0)

    # --- Step 3: keep only the real heartbeats ---
    # A real systolic peak stands out by a large part of the local pulse. The
    # small bump after each peak (the dicrotic notch) does not.
    # Keep the peaks whose prominence is at least 30 % of the local pulse,
    # OR at least 15 mmHg. The second part is needed in phase III of the
    # Valsalva manoeuvre: the beats are small there, but the 4 s window already
    # reaches the big beats of phase IV, so 30 % of it would be too much
    prom = props["prominences"]
    keep = (prom >= 0.3 * local_pulse[peaks]) | (prom >= 15)
    peaks = peaks[keep]

    # --- Step 4: time between beats ---
    # np.diff gives the number of samples between each pair of neighbouring
    # peaks. Dividing by fs turns it into seconds.
    # [normal_beats(...)] then drops the intervals that span a Finapres
    # calibration (see normal_beats), because they are not one real heartbeat
    rr = (np.diff(peaks) / fs)[normal_beats(signal, peaks, fs, check_calibration)]

    return peaks, rr, local_pulse


def mean_artial_pressure(signal, peaks, fs, check_calibration=True):
    """
        signal : blood pressure signal (numpy array) \n
        peaks : sample numbers of the systolic peaks, from systolic_blood_peaks \n
        fs : sampling frequency of the recording [Hz] (float) \n
        check_calibration : False for the model (see normal_beats) \n

        Calculates the mean arterial pressure (MAP) of each heartbeat: the
        average of all the samples between one systolic peak and the next.

        One heartbeat goes from one systolic peak to the next, so the samples
        between them cover exactly one whole beat: the high pressure at the
        peak, the fall, the dicrotic notch and the low pressure before the next
        beat. Their average is the mean pressure during that beat.

        Returns: \n
        map_beat : MAP of each beat [mmHg] \n
        beat_end : sample number where each beat ends (the next peak).
                   Use t[beat_end] to get the time of each MAP value.

        Beats that span a Finapres calibration are skipped, with the same rule as
        in systolic_blood_peaks (the curve goes flat inside the beat, see normal_beats).
        Because of that, map_beat can be shorter than peaks.
    """
    # --- Step 1: find the beats that span a calibration ---
    # During a calibration the curve goes flat and no beats are visible, so the
    # "beat" across it is much too long and its average would be meaningless.
    # normal_beat is a True/False array (see normal_beats):
    # True = normal beat, False = spans a calibration
    normal_beat = normal_beats(signal, peaks, fs, check_calibration)

    # --- Step 2: start and end sample of every normal beat ---
    # peaks[:-1] is every peak except the last  -> the start of each beat
    # peaks[1:]  is every peak except the first -> the end of each beat (the next peak)
    # Example: peaks = [100, 240, 380]  ->  start = [100, 240], end = [240, 380]
    # [normal_beat] then keeps only the beats where normal_beat is True
    beat_start = peaks[:-1][normal_beat]
    beat_end = peaks[1:][normal_beat]

    # --- Step 3: the average of each beat ---
    # zip pairs the starts and ends: (100, 240), (240, 380), ...
    # signal[start:end] is the piece of the curve from this peak up to (not
    # including) the next peak, and .mean() is the average of those samples
    map_beat = []
    for start, end in zip(beat_start, beat_end):
        map_beat.append(signal[start:end].mean())

    # Turn the list into a numpy array, so you can calculate with it
    return np.array(map_beat), beat_end


def pulse_pressure(signal, peaks, fs, check_calibration=True):
    """
        signal : blood pressure signal (numpy array) \n
        peaks : sample numbers of the systolic peaks, from systolic_blood_peaks \n
        fs : sampling frequency of the recording [Hz] (float) \n
        check_calibration : False for the model (see normal_beats) \n

        Calculates the pulse pressure of each heartbeat: the systolic peak minus
        the lowest pressure before the next peak (the diastolic pressure of that
        beat). Both come from the same blood pressure curve.

        Returns: \n
        pp_beat : pulse pressure of each beat [mmHg] \n
        beat_end : sample number where each beat ends (the next peak).
                   Use t[beat_end] to get the time of each value.

        Beats that span a Finapres calibration are skipped (see normal_beats),
        the same as in mean_artial_pressure, so value k of both belongs to the
        same beat.
    """
    normal_beat = normal_beats(signal, peaks, fs, check_calibration)
    beat_start = peaks[:-1][normal_beat]
    beat_end = peaks[1:][normal_beat]

    # signal[start] is the systolic peak, signal[start:end].min() the lowest
    # pressure before the next peak
    pp_beat = [signal[start] - signal[start:end].min()
               for start, end in zip(beat_start, beat_end)]

    return np.array(pp_beat), beat_end


def beat_averge(window_samples, beats):
    """
        window_samples : number of beats in the window, e.g. 5 (int) \n
        beats : one value per heartbeat, e.g. heart rate or MAP (numpy array) \n

        Smooths a per-beat signal with a moving average: each value is replaced
        by the average of the beats around it. With window_samples = 5 that is
        the beat itself, the 2 beats before it and the 2 beats after it.

        This removes the small beat-to-beat jumps, so slower changes (like the
        ones during a Valsalva manoeuvre) are easier to see.

        At the start and end there are fewer than 2 neighbours on one side, so
        the average is taken over the beats that are there.

        Example with window_samples = 5:
            beats  = [80,   82,   90,   84,   86,   88,   81]
            result = [84.0, 84.0, 84.4, 86.0, 85.8, 84.8, 85.0]
            e.g. 86.0 is the mean of 82, 90, 84, 86, 88

        Returns the smoothed values, with the same length as beats.
    """
    # pd.Series so we can use .rolling()
    # rolling(window_samples, center=True): a window of window_samples beats,
    #     centred on the current beat
    # min_periods=1: also give a value at the start and end, where the window
    #     has fewer beats
    # .mean(): the average of the beats in each window
    # .to_numpy(): back to a numpy array
    return pd.Series(beats).rolling(window_samples, center=True, min_periods=1).mean().to_numpy()


def choose_subject():
    """
        Shows the measurement files in DataFolder with a number and asks you to
        choose one in the terminal.

        Returns the chosen file (a Path), or None if you type q.

        Use it like this:
            file = choose_subject()
            if file is None:
                ...                       # you typed q
            df = load_data(file.name, fs)
    """
    files = data_files()

    # Keep asking until you give a valid answer
    while True:
        # Print the list, e.g. "  0: subj 1.1.0211_Export"
        # enumerate gives both the number (i) and the file
        print("\nSubjects:")
        for i, file in enumerate(files):
            print(f"  {i}: {file.stem}")

        # input() waits for you to type something and press Enter.
        # strip() removes spaces before and after
        choice = input("Choose a subject number (q to quit): ").strip()

        # q means quit
        if choice.lower() == "q":
            return None

        # isdigit() checks that the answer is a whole number (so "abc" is not
        # accepted), and the number must be one of the files in the list
        if choice.isdigit() and int(choice) < len(files):
            return files[int(choice)]

        # Anything else: tell the user, and the loop asks again
        print("Not a valid number, try again.")


"""
Run the file: choose a subject in the terminal, and its ECG and blood pressure
get plotted. Close the figure window to choose a new subject, or type q to quit.
"""
if __name__ == "__main__":
    # This part only runs when you run this file directly, not when another
    # file imports functions from it
    import matplotlib.pyplot as plt
    from model_validation import valsalva_phases, VM_START

    fs = 100                 # sampling frequency of the measurements [Hz]
    adc_finapres = 100        # Finapres conversion: 1 V in the file = 100 mmHg
    V_mV_conversion = 1000    # 1 V = 1000 mV
    fontsize = 12

    while True:
        # Let the user choose a measurement file. None means they typed q
        file = choose_subject()
        if file is None:
            break

        # --- Load the chosen subject ---
        name = file.stem                   # used as the plot title
        df = load_data(file.name, fs)
        t = df["Time"].to_numpy()          # time axis [s]

        # .to_numpy() turns a column of the table into a plain numpy array
   #     ecg_lead_1 = df["ECG I"].to_numpy() * V_mV_conversion     # [V] -> [mV]
  #      ecg_lead_2 = df["ECG II"].to_numpy() * V_mV_conversion    # [V] -> [mV]

        # --- Blood pressure ---
        bp = df["Sys BP"].to_numpy() * adc_finapres               # [V] -> [mmHg]
        bp_peaks, rr, _ = systolic_blood_peaks(bp, fs)
        heart_rate = np.array(60 / rr)       # heart rate for each beat [bpm] (60 s / time per beat)
        map_beat, beat_end = mean_artial_pressure(bp, bp_peaks, fs)

        # Heart rate and MAP skip exactly the same calibration beats (same 1.5x
        # rule), so value k of both belongs to the same beat, and t[beat_end]
        # is the time of each value for both

        # --- Smooth heart rate and MAP: average over BEAT_WINDOW beats ---
        heart_rate_smooth = beat_averge(BEAT_WINDOW, heart_rate)
        map_smooth = beat_averge(BEAT_WINDOW, map_beat)

        # --- Filter the ECG signals ---
        # Lead I is multiplied by -1 (flipped upside down) so its R-peaks point up
     #   ecg_lead_1_processed = -ecg_processing(ecg_lead_1, fs)
     #   ecg_lead_2_processed = ecg_processing(ecg_lead_2, fs)

        # --- Plot: three plots above each other with a shared time axis ---
        # sharex=True: zooming in one plot zooms in all three
        linewidth = 0.5
        fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
        #fig.suptitle(name.rsplit(".", 1)[0])

        ax1.plot(t, bp, linewidth=linewidth)
        #ax1.plot(t[bp_peaks], bp[bp_peaks], "x")
        ax1.set_ylabel("BP(mmHg)",  fontsize = fontsize)
        ax1.set_xlim(50, 120)
        ax1.plot(t[beat_end], map_smooth, 'r',  label = "MAP", linewidth = 2)

        ax2.plot(t[beat_end], heart_rate_smooth, 'g', label = "HR", linewidth = 2)
        ax2.set_ylabel("HR (bpm)",  fontsize = fontsize)
        ax2.set_xlabel("Time [s]",  fontsize = fontsize)
        ax2.set_ylim(30, 200)

        # --- Valsalva phases: one coloured band per phase in both plots ---
        # valsalva_phases gives (name, start [s], end [s]) for phase I, II, III, IV
        # The strain start of this subject, from its file (VM_START if it has none yet)
        phases = valsalva_phases(read_vm_start(df, VM_START))
        for ax in (ax1, ax2):
            for i, (label, start, end) in enumerate(phases):
                ax.axvspan(start, end, color=f"C{i + 2}", alpha=0.15, linewidth=0)

        # Write I, II, III, IV in the middle of each band, near the top of the BP plot.
        # get_xaxis_transform(): x in seconds, y from 0 (bottom) to 1 (top)
        for label, start, end in phases:
            ax1.text((start + end) / 2, 0.97, label, transform=ax1.get_xaxis_transform(),
                     ha="center", va="top", fontsize=fontsize, fontweight="bold")

        ax1.legend(loc="upper right", fontsize=fontsize)
       # ax2.legend(loc="upper right", fontsize=fontsize)

        # The numbers on the axes, same size as the rest
        ax1.tick_params(labelsize=fontsize)
        ax2.tick_params(labelsize=fontsize)
        # plt.show() waits here until you close the figure window,
        # then the loop starts again and you can choose a new subject
        fig.savefig("VM_messuremtn.png", dpi=300)
        plt.show()

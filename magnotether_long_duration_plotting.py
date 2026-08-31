"""
magnotether_long_duration_plotting.py

A single script that does the following: import HDF5 raw data -> align trials -> interpolate
and filter magnotether angle -> compute angular velocity -> remove saccades ->
extract LED-panel gains -> plot.

"""

import os
import sys
import argparse
from fnmatch import fnmatch
import pickle
import copy
from collections import Counter
from itertools import groupby

import numpy as np
import h5py
import scipy.signal as sig
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import seaborn as sns


plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42


# ============================================================================
# SECTION 1 -- HDF5  RAW DATA IMPORT
# The HDF5 data is raw data collected with the magnotether arena tracker
# ============================================================================

def get_topics_from_hdf5_to_dict(datapaths):
    """
    Reads every hdf5 file in `datapaths` and collects each ROS topic into a
    list (one array per fly/file). Returns a dict keyed by topic name.
    """
    all_ros_ts = []
    all_ts_bag = []
    all_elapsed_time = []
    all_trial_index = []
    all_trial_elapsed_time = []
    all_panels_running = []
    all_panels_started = []
    all_panels_stopped = []

    all_magnotether_angle = []
    all_magnotether_ros_tstamps = []
    all_magnotether_bag_tstamps = []

    all_ledpanels_ros_tstamps = []
    all_ledpanels_command = []
    all_ledpanels_1 = []
    all_ledpanels_2 = []
    all_ledpanels_3 = []
    all_ledpanels_4 = []
    all_ledpanels_5 = []
    all_ledpanels_6 = []

    for i in range(len(datapaths)):
        f = h5py.File(datapaths[i], "r")

        ros_ts = np.asarray(f['ros_tstamps'])
        ts_bag = np.asarray(f['tstamps'])
        elapsed_time = np.asarray(f['elapsed_time'])
        trial_index = np.asarray(f['current_trial_index'])
        trial_elapsed_time = np.asarray(f['trial_e_time'])

        panels_running = np.asarray(f['panels_action_running'])
        panels_started = np.asarray(f['panels_action_started'])
        panels_stopped = np.asarray(f['panels_action_stopped'])

        magnotether_angle = np.asarray(f['magnotether_angle'])
        magnotether_ros_tstamps = np.asarray(f['magnotether_ros_tstamps'])
        magnotether_bag_tstamps = np.asarray(f['magnotether_tstamps'])

        ledpanels_ros_tstamps = np.asarray(f['ledpanels_ros_tstamps'])
        ledpanels_command = np.asarray(f['ledpanels_panels_command'])
        ledpanels_1 = np.asarray(f['ledpanels_panels_arg1'])
        ledpanels_2 = np.asarray(f['ledpanels_panels_arg2'])
        ledpanels_3 = np.asarray(f['ledpanels_panels_arg3'])
        ledpanels_4 = np.asarray(f['ledpanels_panels_arg4'])
        ledpanels_5 = np.asarray(f['ledpanels_panels_arg5'])
        ledpanels_6 = np.asarray(f['ledpanels_panels_arg6'])

        all_ros_ts.append(ros_ts)
        all_ts_bag.append(ts_bag)
        all_elapsed_time.append(elapsed_time)
        all_trial_index.append(trial_index)
        all_trial_elapsed_time.append(trial_elapsed_time)
        all_panels_running.append(panels_running)
        all_panels_started.append(panels_started)
        all_panels_stopped.append(panels_stopped)
        all_magnotether_angle.append(magnotether_angle)
        all_magnotether_ros_tstamps.append(magnotether_ros_tstamps)
        all_magnotether_bag_tstamps.append(magnotether_bag_tstamps)
        all_ledpanels_1.append(ledpanels_1)
        all_ledpanels_2.append(ledpanels_2)
        all_ledpanels_3.append(ledpanels_3)
        all_ledpanels_4.append(ledpanels_4)
        all_ledpanels_5.append(ledpanels_5)
        all_ledpanels_6.append(ledpanels_6)
        all_ledpanels_command.append(ledpanels_command)
        all_ledpanels_ros_tstamps.append(ledpanels_ros_tstamps)

        f.close()

    return {
        "all_bag_ts": all_ts_bag,
        "all_ros_ts": all_ros_ts,
        "all_elapsed_time": all_elapsed_time,
        "all_trial_index": all_trial_index,
        "all_trial_elapsed_time": all_trial_elapsed_time,
        "all_panels_running": all_panels_running,
        "all_panels_started": all_panels_started,
        "all_panels_stopped": all_panels_stopped,
        "all_magnotether_angle": all_magnotether_angle,
        "all_magnotether_ros_tstamps": all_magnotether_ros_tstamps,
        "all_magnotether_bag_tstamps": all_magnotether_bag_tstamps,
        "all_ledpanels_1": all_ledpanels_1,
        "all_ledpanels_2": all_ledpanels_2,
        "all_ledpanels_3": all_ledpanels_3,
        "all_ledpanels_4": all_ledpanels_4,
        "all_ledpanels_5": all_ledpanels_5,
        "all_ledpanels_6": all_ledpanels_6,
        "all_ledpanels_command": all_ledpanels_command,
        "all_ledpanels_ros_tstamps": all_ledpanels_ros_tstamps,
    }


# ============================================================================
# SECTION 2 -- TRIAL TIME/FRAME ALIGNMENT + INTERPOLATION
# ============================================================================

def find_nearest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return array[idx]


def find_nearest_idx(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return idx


def get_all_trial_start_n_end_times(number_trials, all_elapsed_time, all_trial_index):
    """Start/end times (in the arena/vdesert clock) of each trial, per fly."""
    all_start_times, all_end_times = [], []
    for i in range(len(all_elapsed_time)):
        start_times_trials, end_times_trials = [], []
        for j in range(number_trials):
            start_time = all_elapsed_time[i][np.where(all_trial_index[i] == j)][0]
            end_time = all_elapsed_time[i][np.where(all_trial_index[i] == j)][-1]
            start_times_trials.append(start_time)
            end_times_trials.append(end_time)
        all_start_times.append(start_times_trials)
        all_end_times.append(end_times_trials)
    return all_start_times, all_end_times


def get_closest_start_n_end_times(all_start_times, all_end_times, tt):
    """Map arena-clock start/end times onto the closest timestamps in `tt`
    (e.g. the magnotether topic's own clock)."""
    all_start_times_m, all_end_times_m = [], []
    for i in range(len(all_start_times)):
        start_times_trials_m, end_times_trials_m = [], []
        for j in range(len(all_start_times[0])):
            start_times_trials_m.append(find_nearest(tt[i], all_start_times[i][j]))
            end_times_trials_m.append(find_nearest(tt[i], all_end_times[i][j]))
        all_start_times_m.append(start_times_trials_m)
        all_end_times_m.append(end_times_trials_m)
    return all_start_times_m, all_end_times_m


def get_closest_start_n_end_frames(all_start_times, all_end_times, tt):
    """Same as above but returns the frame index instead of the time value."""
    all_start_frames_m, all_end_frames_m = [], []
    for i in range(len(all_start_times)):
        start_frames_trials_m, end_frames_trials_m = [], []
        for j in range(len(all_start_times[0])):
            start_frames_trials_m.append(find_nearest_idx(tt[i], all_start_times[i][j]))
            end_frames_trials_m.append(find_nearest_idx(tt[i], all_end_times[i][j]))
        all_start_frames_m.append(start_frames_trials_m)
        all_end_frames_m.append(end_frames_trials_m)
    return all_start_frames_m, all_end_frames_m


def get_all_elapsed_time(my_list):
    all_t_elapsed = []
    for i in range(len(my_list)):
        all_t_elapsed.append(my_list[i] - my_list[i][0])
    return all_t_elapsed


def get_start_n_end_times_m(all_start_times, all_end_times, reg_t):
    """Snap arbitrary start/end times onto the regular time grid `reg_t`."""
    all_start_times_m, all_end_times_m = [], []
    for i in range(len(all_start_times)):
        start_times_trials_m, end_times_trials_m = [], []
        for j in range(len(all_start_times[0])):
            start_times_trials_m.append(find_nearest(reg_t, all_start_times[i][j]))
            end_times_trials_m.append(find_nearest(reg_t, all_end_times[i][j]))
        all_start_times_m.append(start_times_trials_m)
        all_end_times_m.append(end_times_trials_m)
    return all_start_times_m, all_end_times_m


def get_start_n_end_frames_m(all_start_times, all_end_times, reg_t):
    all_start_frames_m, all_end_frames_m = [], []
    for i in range(len(all_start_times)):
        start_frames_trials_m, end_frames_trials_m = [], []
        for j in range(len(all_start_times[0])):
            start_frames_trials_m.append(find_nearest_idx(reg_t, all_start_times[i][j]))
            end_frames_trials_m.append(find_nearest_idx(reg_t, all_end_times[i][j]))
        all_start_frames_m.append(start_frames_trials_m)
        all_end_frames_m.append(end_frames_trials_m)
    return all_start_frames_m, all_end_frames_m


def interpolate_within_each_trial(time_per_trial, fps, topic_start_idx, topic_end_idx,
                                   topic_tstamps, topic_values):
    """
    Interpolates the (unwrapped) angle topic onto a regular time grid,
    doing the interpolation SEPARATELY within each trial (so a gap/dropout
    at a trial boundary can't smear values across trials), then
    concatenates all trials back into one flat trace.
    """
    reg_topic = []
    for j in range(len(time_per_trial)):
        t_trial = [0, time_per_trial[j]]
        reg_t_trial = np.linspace(t_trial[0], t_trial[-1], (t_trial[-1] * fps))

        a = topic_start_idx[j]
        b = topic_end_idx[j]

        topic_trial_tstamps = topic_tstamps[a:b] - topic_tstamps[a]
        topic_unwrapped = np.rad2deg(np.unwrap(np.deg2rad(topic_values)))
        topic_trial_values = topic_unwrapped[a:b]

        f_i = interp1d(topic_trial_tstamps, topic_trial_values, bounds_error=False)
        reg_topic.append(f_i(reg_t_trial))

    return [item for sublist in reg_topic for item in sublist]


# ============================================================================
# SECTION 3 -- ANGLE FILTERING
# ============================================================================

def filter_angles_savgol(angles_deg_uw):
    """Savitzky-Golay smooth the (already unwrapped) angle trace, then
    re-wrap it back to [-180, 180]."""
    window = 17
    polyorder = 3
    filtered_angles = sig.savgol_filter(angles_deg_uw, window, polyorder, 0)

    filtered_angles_rad = np.deg2rad(filtered_angles)
    filtered_angles_wr_rad = np.arctan2(np.sin(filtered_angles_rad), np.cos(filtered_angles_rad))
    return np.rad2deg(filtered_angles_wr_rad)


def get_all_magnotether_filt_angles(all_magnotether_angles_uw):
    return [filter_angles_savgol(a) for a in all_magnotether_angles_uw]


# ============================================================================
# SECTION 4 -- ANGULAR VELOCITY
#
# NOTE: get_angvel() uses a "double-angle" unwrap (p_2x = (2*p) % 360, then
# unwrap, then divide the filtered derivative by 2).
# ============================================================================

def get_angvel(t, p, window=17, polyorder=3):
    p = p + 180.0
    p_2x = (2 * p) % 360.0
    p_2x_unwrap = np.unwrap(p_2x, discont=180.0, period=360.0)
    p_2x_filt = sig.savgol_filter(p_2x_unwrap, window, polyorder, 0)
    dp_filt = sig.savgol_filter(p_2x_unwrap, window, polyorder, 1) / 2.0
    info = {'p_2x': p_2x_unwrap, 'p_2x_filt': p_2x_filt}
    return dp_filt, info


def get_all_angvel(reg_t, all_magnotether_angles_exp_uw_interp):
    dt = reg_t[1] - reg_t[0]
    all_angvels = []
    for i in range(len(all_magnotether_angles_exp_uw_interp)):
        angles_rad = np.deg2rad(all_magnotether_angles_exp_uw_interp[i])
        angles_wr_rad = np.arctan2(np.sin(angles_rad), np.cos(angles_rad))
        angles_wr_deg = np.rad2deg(angles_wr_rad)
        ang_vel, info = get_angvel(reg_t, angles_wr_deg, window=17, polyorder=3)
        all_angvels.append(ang_vel / dt)
    return all_angvels


# ============================================================================
# SECTION 5 -- LED PANEL / CLOSED-LOOP GAIN EXTRACTION
# ============================================================================

def get_idx_panels_commands(ledpanels_command):
    idx_pat_command = [i for i, x in enumerate(ledpanels_command) if x == b'set_pattern_id']
    idx_gain_command = [i for i, x in enumerate(ledpanels_command) if x == b'send_gain_bias']
    idx_stop_command = [i for i, x in enumerate(ledpanels_command) if x == b'stop']
    return idx_pat_command, idx_gain_command, idx_stop_command


def get_ledpanels_command_idxs(all_ledpanels_command):
    all_idx_pat, all_idx_gain, all_idx_stop = [], [], []
    for i in range(len(all_ledpanels_command)):
        idx_pat, idx_gain, idx_stop = get_idx_panels_commands(all_ledpanels_command[i])
        all_idx_pat.append(idx_pat)
        all_idx_gain.append(idx_gain)
        all_idx_stop.append(idx_stop)
    return all_idx_pat, all_idx_gain, all_idx_stop


def find_ledpanels_gains_value(all_ledpanels_1, all_idx_gain_command):
    all_gains_values = []
    for i in range(len(all_idx_gain_command)):
        gains_file = [all_ledpanels_1[i][j] for j in all_idx_gain_command[i]]
        all_gains_values.append(gains_file)
    return all_gains_values


def insert_dark_trial_gain(all_gains_values, dark_trials):
    """The gain command isn't sent during dark trials, so those slots are
    missing from the raw list -- reinsert a 0 gain at each dark-trial index
    so the gains list lines up 1:1 with type_each_trial."""
    all_gains = copy.deepcopy(all_gains_values)
    for i in range(len(all_gains_values)):
        for j in range(len(dark_trials)):
            all_gains[i].insert(dark_trials[j], 0)
    return all_gains


def get_ledpanels_gains(all_ledpanels_command, all_ledpanels_1, dark_trials):
    _, all_idx_gain_command, _ = get_ledpanels_command_idxs(all_ledpanels_command)
    all_gains_value = find_ledpanels_gains_value(all_ledpanels_1, all_idx_gain_command)
    return insert_dark_trial_gain(all_gains_value, dark_trials)


# ============================================================================
# SECTION 6 -- SACCADE DETECTION
# ============================================================================

def findSacs(headingVelo, headingVelo_sg, headingVeloThresh=60.):
    """Flags local extrema in angular velocity that exceed threshold as
    saccades and NaNs out the epoch around each one."""
    headingVelo_noSacs = np.copy(headingVelo)

    def findS_s_e_Idcs(idx, angV):
        lastIdx = angV.shape[0] - 1
        k, onIdx, chkMore = 0, None, True
        refSign = np.sign(angV[idx])
        while chkMore:
            k += 1
            if refSign != np.sign(angV[idx - k]):
                onIdx = idx - k + 1
                chkMore = False
        k, offIdx, chkMore = 0, None, True
        while chkMore and idx + k + 1 < lastIdx:
            k += 1
            if refSign != np.sign(angV[idx + k]):
                offIdx = idx + k
                chkMore = False
        if offIdx is None:
            offIdx = lastIdx
        return onIdx, offIdx

    headingVeloMxThr = np.zeros_like(headingVelo)
    headingVeloMnThr = np.zeros_like(headingVelo)
    sacIdcxAll = np.zeros_like(headingVelo) * np.nan
    sacIdcxl = np.zeros_like(headingVelo) * np.nan
    sacIdcxr = np.zeros_like(headingVelo) * np.nan

    reboundIds = 5
    for idx in range(reboundIds, len(headingVelo) - reboundIds):
        if headingVelo[idx] >= headingVelo[idx - 1] and headingVelo[idx] >= headingVelo[idx + 1] \
                and headingVelo[idx] > headingVeloThresh:
            headingVeloMxThr[idx] = headingVelo[idx]
            sacIdcxAll[idx] = headingVelo[idx]
            sacIdcxr[idx] = headingVelo[idx]
        elif headingVelo[idx] <= headingVelo[idx - 1] and headingVelo[idx] <= headingVelo[idx + 1] \
                and headingVelo[idx] < -headingVeloThresh:
            headingVeloMnThr[idx] = headingVelo[idx]
            sacIdcxAll[idx] = headingVelo[idx]
            sacIdcxl[idx] = headingVelo[idx]

    for idx in range(int(1.4 * reboundIds), len(headingVelo) - int(1.4 * reboundIds)):
        if abs(headingVeloMxThr[idx]) > 0:
            onIdx, offIdx = findS_s_e_Idcs(idx, headingVelo)
            headingVelo_noSacs[onIdx:offIdx] = np.nan
        if abs(headingVeloMnThr[idx]) > 0:
            onIdx, offIdx = findS_s_e_Idcs(idx, headingVelo)
            headingVelo_noSacs[onIdx:offIdx] = np.nan

    return headingVelo_noSacs, sacIdcxAll, sacIdcxl, sacIdcxr


def overfilter_ang_vel(ang_vel, w):
    """Heavily-smoothed ('overfiltered') version of the angular velocity
    trace, used as a local baseline: saccades are detected as deviations
    from THIS trace, not from zero, so they get picked up even during a
    sustained turn."""
    window = w
    polyorder = 1
    ang_vel = np.asarray(ang_vel, dtype=float)
    nan_mask = np.isnan(ang_vel) | np.isinf(ang_vel)
    if nan_mask.all():
        return np.full_like(ang_vel, np.nan)
    filled = ang_vel.copy()
    if nan_mask.any():
        idx = np.arange(ang_vel.size)
        filled[nan_mask] = np.interp(idx[nan_mask], idx[~nan_mask], ang_vel[~nan_mask])
    return sig.savgol_filter(filled, window, polyorder, 0)


def get_all_overfiltered_velos(all_velos, window):
    return [overfilter_ang_vel(v, window) for v in all_velos]


def get_all_nosacc_velos(all_velos, all_overfilt_velos, threshold):

    all_nosaccs_velos, all_saccs_lr_idx = [], []
    all_saccs_l_idx, all_saccs_r_idx, all_saccs_thresh = [], [], []
    for i in range(len(all_velos)):
        VeloThresholdDeg = np.nanstd(all_velos[i] - all_overfilt_velos[i]) * threshold
        detrended_angvelo = all_velos[i] - all_overfilt_velos[i]
        velo_detrended_nosaccs, saccs_lr, saccs_l, saccs_r = findSacs(
            detrended_angvelo, all_velos[i], VeloThresholdDeg)

        velo_nosaccs = np.copy(all_velos[i])
        velo_nosaccs[np.isnan(velo_detrended_nosaccs)] = np.nan

        all_nosaccs_velos.append(velo_nosaccs)
        all_saccs_lr_idx.append(saccs_lr)
        all_saccs_l_idx.append(saccs_l)
        all_saccs_r_idx.append(saccs_r)
        all_saccs_thresh.append(VeloThresholdDeg)
    return all_nosaccs_velos, all_saccs_lr_idx, all_saccs_l_idx, all_saccs_r_idx, all_saccs_thresh


def get_all_nosacc_velos_loop(all_velos, reg_t):
    """
    Two-pass saccade removal:
      pass 1: overfilter window=17*3, threshold=2  -> remove obvious saccades
      (re-interpolate over the NaN gaps)
      pass 2: overfilter window=17*2+1, threshold=3 -> catch anything missed

    Then merges the saccade flags found in both passes and applies them to
    the ORIGINAL (not doubly-filtered) velocity trace.
    """
    all_overfilt_velos_1 = get_all_overfiltered_velos(all_velos, window=17 * 3)
    threshold = 2
    all_nosaccs_velos_1, all_saccs_idx_1, all_saccs_l_idx_1, all_saccs_r_idx_1, _ = \
        get_all_nosacc_velos(all_velos, all_overfilt_velos_1, threshold)

    all_nosaccs_velos_1_interp = []
    for i in range(len(all_nosaccs_velos_1)):
        v1 = all_nosaccs_velos_1[i]
        valid = ~np.isnan(v1)
        f_a = interp1d(np.array(reg_t[valid]), np.array(v1[valid]), bounds_error=False)
        all_nosaccs_velos_1_interp.append(f_a(reg_t))

    all_overfilt_velos = get_all_overfiltered_velos(all_nosaccs_velos_1_interp, window=17 * 2 + 1)
    threshold = 3.
    all_nosaccs_velos_2, all_saccs_idx_2, all_saccs_l_idx_2, all_saccs_r_idx_2, _ = \
        get_all_nosacc_velos(all_nosaccs_velos_1, all_overfilt_velos, threshold)

    all_saccs_idx, all_saccs_l_idx, all_saccs_r_idx = [], [], []
    for i in range(len(all_saccs_idx_2)):
        saccs_id = all_nosaccs_velos_2[i] + all_nosaccs_velos_1[i]
        saccs_l_idx = np.array([a1 if not np.isnan(a1) else b1
                                 for a1, b1 in zip(all_saccs_l_idx_2[i], all_saccs_l_idx_1[i])])
        saccs_r_idx = np.array([a1 if not np.isnan(a1) else b1
                                 for a1, b1 in zip(all_saccs_r_idx_2[i], all_saccs_r_idx_1[i])])
        all_saccs_idx.append(saccs_id)
        all_saccs_l_idx.append(saccs_l_idx)
        all_saccs_r_idx.append(saccs_r_idx)

    all_nosaccs_velos = copy.deepcopy(all_velos)
    for i in range(len(all_nosaccs_velos)):
        idxs = np.isnan(all_saccs_idx[i])
        all_nosaccs_velos[i][idxs] = np.nan

    return all_nosaccs_velos, all_saccs_idx, all_saccs_l_idx, all_saccs_r_idx, all_overfilt_velos


def get_all_interp_after_saccs(all_nosaccs_velos, reg_t):
    """Linearly interpolate over the NaN gaps left by saccade removal, so
    the trace is continuous again for averaging/plotting. Edges outside the
    range of valid data are clamped to the nearest valid value (same fix as
    the angle interpolation step) rather than left as NaN, since a saccade
    landing at the very start/end of a fly's recording would otherwise leave
    that fly's trace edge as NaN going into the mean/CI computation."""
    all_interp = []
    for i in range(len(all_nosaccs_velos)):
        v1 = all_nosaccs_velos[i]
        valid = ~np.isnan(v1)
        if not valid.any():
            all_interp.append(np.full_like(v1, np.nan))
            continue
        edge_lo = v1[valid][0]
        edge_hi = v1[valid][-1]
        f_a = interp1d(np.array(reg_t[valid]), np.array(v1[valid]), bounds_error=False,
                        fill_value=(edge_lo, edge_hi))
        all_interp.append(f_a(reg_t))
    return all_interp


# ============================================================================
# SECTION 7 -- BOOTSTRAPPED CONFIDENCE INTERVALS
# ============================================================================

def get_one_bootstrapped_mean(data):

    indices = np.random.randint(0, len(data), len(data))
    return np.nanmean([data[i] for i in indices], axis=0)


def get_95_confidence_intervals_mean(data, iterations=100):
    bootstrapped_data = np.nanmean(data, axis=0)
    for _ in range(iterations):
        bootstrapped_data = np.vstack((bootstrapped_data, get_one_bootstrapped_mean(data)))
    bootstrapped_data.sort(axis=0)
    index_hi = int(iterations * 0.975)
    index_lo = int(iterations * 0.025)
    return bootstrapped_data[index_lo, :], bootstrapped_data[index_hi, :]


# ============================================================================
# SECTION 8 -- CONFIG
# ============================================================================

ROOT_DIR = '/Users/fponce/flytrim_paper_2025/data_and_code'
OUT_DIR = os.path.join(ROOT_DIR, 'processed')
FIG_DIR = os.path.join(ROOT_DIR, 'figures')
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

EXPERIMENTS = {

    'MA_031021': dict(
        data_subdir='MA_031021',
        time_each_trial=[180, 180, 900],
        type_each_trial=['dark', 'moving', 'dark'],
        expected_fps=30,
        tstamp_key='all_magnotether_ros_tstamps',
        direction_trial_idx=1,
        direction_sentinel=-99,
        g_t_av_f=-1.82,
        clol_downsample_factor=10,
    ),

}


def list_experiments():
    print('Available experiments:')
    for name, c in EXPERIMENTS.items():
        print(f'  {name:12s}  ({len(c["time_each_trial"])} trials, '
              f'{sum(c["time_each_trial"])}s total)')


parser = argparse.ArgumentParser(
    description='Import + process + plot one MA experiment directory at a time.')
parser.add_argument('experiment', nargs='?', default=None,
                     help='Experiment name, e.g. MA_021221. Omit to list available experiments.')
parser.add_argument('--plot-raw', action='store_true',
                     help='Also save a per-fly raw angular-velocity QC plot (slower, more files).')
parser.add_argument('--general-plots', action='store_true',
                     help='Also produce the generic QC-style mean_angvel and per-trial-means '
                          'plots (apply_ma_plot_style), in addition to the confirmed/reconstructed '
                          'publication-style clol figure. Off by default so a normal run only '
                          'produces the one figure you actually want.')
args = parser.parse_args()

if args.experiment is None:
    list_experiments()
    print('\nUsage: python3 magnotether_data_analysis.py <experiment_name> [--plot-raw]')
    sys.exit(0)

if args.experiment not in EXPERIMENTS:
    print(f"Unknown experiment '{args.experiment}'.\n")
    list_experiments()
    sys.exit(1)

EXP_NAME = args.experiment
cfg = EXPERIMENTS[EXP_NAME]
dataDir = os.path.join(ROOT_DIR, cfg['data_subdir'])
time_each_trial = cfg['time_each_trial']
type_each_trial = cfg['type_each_trial']
expected_fps = cfg['expected_fps']

assert len(time_each_trial) == len(type_each_trial)
number_trials = len(time_each_trial)
experiment_time = int(np.sum(time_each_trial))
dark_trials = [i for i, x in enumerate(type_each_trial) if x == 'dark']

print(f'Running pipeline for {EXP_NAME}')
print(f'Data directory: {dataDir}')


# ============================================================================
# SECTION 9 -- FIND FILES + IMPORT
# ============================================================================

datapaths = []
for path, subdirs, files in os.walk(dataDir):
    for name in files:
        if fnmatch(name, "*.hdf5"):
            datapaths.append(os.path.join(path, name))

print(f'{len(datapaths)} hdf5 files found')
if len(datapaths) == 0:
    raise FileNotFoundError(f'No .hdf5 files found under {dataDir}')

all_rostopics_rawdata = get_topics_from_hdf5_to_dict(datapaths)

all_trial_index = all_rostopics_rawdata['all_trial_index']
all_ros_ts = all_rostopics_rawdata['all_ros_ts']
all_magnotether_tstamps = all_rostopics_rawdata[cfg['tstamp_key']]
all_magnotether_angle = all_rostopics_rawdata['all_magnotether_angle']
all_ledpanels_ros_tstamps = all_rostopics_rawdata['all_ledpanels_ros_tstamps']
all_ledpanels_command = all_rostopics_rawdata['all_ledpanels_command']
all_ledpanels_1 = all_rostopics_rawdata['all_ledpanels_1']

n_flies = len(datapaths)
print(f'{n_flies} flies loaded')


# ============================================================================
# SECTION 10 -- TRIAL ALIGNMENT + INTERPOLATION + FILTERING + ANGVEL
# ============================================================================

all_start_times_ma, all_end_times_ma = get_all_trial_start_n_end_times(
    number_trials, all_ros_ts, all_trial_index)

all_start_times_m, all_end_times_m = get_closest_start_n_end_times(
    all_start_times_ma, all_end_times_ma, all_magnotether_tstamps)

all_start_frames_m, all_end_frames_m = get_closest_start_n_end_frames(
    all_start_times_ma, all_end_times_ma, all_magnotether_tstamps)

print(f'{len(all_start_frames_m[0])} start times/frames per fly (expect {number_trials})')

reg_t = np.linspace(0, experiment_time, experiment_time * expected_fps)

all_angles_uw_interp = []
for i in range(n_flies):
    interp_angles = interpolate_within_each_trial(
        time_each_trial, expected_fps,
        all_start_frames_m[i], all_end_frames_m[i],
        all_magnotether_tstamps[i], all_magnotether_angle[i])
    all_angles_uw_interp.append(interp_angles)

all_angles_uw_interp_reg = []
for i in range(n_flies):
    interp_angles = np.asarray(all_angles_uw_interp[i])
    valid = ~np.isnan(interp_angles)
    if not valid.any():
        raise ValueError(
            f'Fly {i} ({datapaths[i]}) has no valid interpolated angle data at all -- '
            f'check this file / this fly\'s trial alignment before continuing.')

    edge_lo = interp_angles[valid][0]
    edge_hi = interp_angles[valid][-1]
    f_i = interp1d(reg_t[valid], interp_angles[valid], bounds_error=False,
                    fill_value=(edge_lo, edge_hi))
    reg_topic = f_i(reg_t)

    n_nan = np.isnan(reg_topic).sum()
    if n_nan > 0:
        raise ValueError(
            f'Fly {i} ({datapaths[i]}) still has {n_nan} NaN samples after edge-clamping -- '
            f'there may be a large interior gap in the raw data for this fly. '
            f'Inspect all_angles_uw_interp[{i}] before continuing.')

    all_angles_uw_interp_reg.append(reg_topic)

all_angles = get_all_magnotether_filt_angles(all_angles_uw_interp_reg)
all_angvelos = get_all_angvel(reg_t, all_angles_uw_interp_reg)


# ============================================================================
# SECTION 11 -- REBUILD TRIAL START/END ON THE REGULAR TIMEBASE
# ============================================================================

exp_start_frames_arr = np.concatenate(
    ([0], np.cumsum(time_each_trial[:-1]) * expected_fps)).astype(int)
exp_end_frames_arr = ((np.cumsum(time_each_trial) * expected_fps) - 1).astype(int)

all_start_times_m_e, all_end_times_m_e = [], []
for i in range(n_flies):
    all_start_times_m_e.append([reg_t[f] for f in exp_start_frames_arr])
    all_end_times_m_e.append([reg_t[f] for f in exp_end_frames_arr])

all_start_times, all_end_times = get_start_n_end_times_m(all_start_times_m_e, all_end_times_m_e, reg_t)
all_start_frames, all_end_frames = get_start_n_end_frames_m(all_start_times_m_e, all_end_times_m_e, reg_t)


# ============================================================================
# SECTION 12 -- LED PANEL GAINS
# ============================================================================

all_ledpanels_te = get_all_elapsed_time(all_ledpanels_ros_tstamps)
all_gains = get_ledpanels_gains(all_ledpanels_command, all_ledpanels_1, dark_trials)


# ============================================================================
# SECTION 13 -- SAVE PROCESSED DATA
# ============================================================================

all_processed_rawdata = {
    "experiment_name": EXP_NAME,
    "time_each_trial": time_each_trial,
    "type_each_trial": type_each_trial,
    "all_trial_start_times": all_start_times,
    "all_trial_end_times": all_end_times,
    "all_trial_start_frames": all_start_frames,
    "all_trial_end_frames": all_end_frames,
    "all_gains": all_gains,
    "all_angles": all_angles,
    "all_velos": all_angvelos,
    "reg_t": reg_t,
    "datapaths": datapaths,
}

pik_filename = os.path.join(OUT_DIR, f'{EXP_NAME}_preprocessed.p')
with open(pik_filename, 'wb') as f:
    pickle.dump(all_processed_rawdata, f)
print(f'{EXP_NAME}: preprocessed data saved to {pik_filename}')


# ============================================================================
# SECTION 14a -- FLIP OPEN-LOOP TRIAL DIRECTION
#
# ============================================================================

DIRECTION_TRIAL_IDX = cfg.get('direction_trial_idx')
DIRECTION_SENTINEL = cfg.get('direction_sentinel', -99)

if DIRECTION_TRIAL_IDX is not None:
    n_flipped = 0
    all_angvelos_dirfixed = []
    for i in range(n_flies):
        if all_gains[i][DIRECTION_TRIAL_IDX] == DIRECTION_SENTINEL:
            all_angvelos_dirfixed.append(all_angvelos[i] * -1)
            n_flipped += 1
        else:
            all_angvelos_dirfixed.append(all_angvelos[i])
    all_angvelos = all_angvelos_dirfixed
    print(f'Direction-flip applied: {n_flipped}/{n_flies} flies flipped '
          f'(gain[{DIRECTION_TRIAL_IDX}] == {DIRECTION_SENTINEL})')
else:
    print('No direction-flip configured for this experiment -- if this experiment has a '
          'randomized-direction open-loop trial, the mean trace below may cancel out.')


# ============================================================================
# SECTION 14 -- SACCADE REMOVAL
# ============================================================================

all_nosaccs_velos_2, all_saccs_id, all_saccs_l_idx, all_saccs_r_idx, all_overfilt_velos = \
    get_all_nosacc_velos_loop(all_angvelos, reg_t)

all_nosaccs_velos = get_all_interp_after_saccs(all_nosaccs_velos_2, reg_t)


# ============================================================================
# SECTION 15 -- PLOTTING
# ============================================================================

PLOT_RAW_PER_FLY = args.plot_raw

# background_color: matches MA_plot_functions_basic_analysis.py's
# color_trial_background() exactly -- [facecolor, alpha] per trial type.
trial_background_color = {
    'dark': ['gray', 0.2],
    'moving': ['darkseagreen', 0.4],
    'static': ['darkseagreen', 0.2],
}


def shade_trials(ax, start_times, end_times, types):
    for s, e, ttype in zip(start_times, end_times, types):
        color, alpha = trial_background_color.get(ttype, ['white', 0.0])
        ax.axvspan(s, e, facecolor=color, alpha=alpha)


def apply_ma_plot_style(ax, xlabel='time (s)', ylabel='angular velocity (deg/s)', title=None):
    """Applies the exact tick/spine/label formatting used throughout
    MA_plot_functions_MA_081621.py and MA_plot_functions_basic_analysis.py."""
    ax.axhline(y=0.0, color='gray', linestyle='-', linewidth=0.9)

    ax.set_xlabel(xlabel, fontsize=20)
    ax.set_ylabel(ylabel, fontsize=20)
    if title is not None:
        ax.set_title(str(title), fontsize=20)

    sns.despine(ax=ax, offset=10, trim=False)
    ax.tick_params(direction='in', length=8, width=2)
    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)
    ax.yaxis.set_tick_params(labelsize=20)
    ax.xaxis.set_tick_params(labelsize=20)


sns.set_style("ticks")

if PLOT_RAW_PER_FLY:
    for i in range(n_flies):
        fig, ax = plt.subplots(figsize=(14, 7), facecolor='w', edgecolor='k')
        ax.plot(reg_t, all_angvelos[i], color='k', linewidth=1.5, alpha=1, zorder=2)
        shade_trials(ax, all_start_times[i], all_end_times[i], type_each_trial)
        fly_label = f'fly_{i}_{os.path.basename(datapaths[i])}'
        apply_ma_plot_style(ax, title=fly_label)
        plt.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, f'{EXP_NAME}_fly{i}_raw.png'), dpi=150)
        plt.close(fig)
    print(f'Saved {n_flies} raw per-fly QC plots to {FIG_DIR}')

# ============================================================================

# ============================================================================

CLOL_PATCOLOR = '#31a354'   # pattern/target reference line color
CLOL_CI_COLOR = '#969696'   # CI line color (drawn as two lines, not fill_between)
CLOL_TRACE_LW = 0.5
CLOL_PATTERN_LW = 1.0
CLOL_SPINE_LW = 1.0
CLOL_FONTSIZE = 8
CLOL_TICK_LEN = 3
CLOL_TICK_PAD = 2
CLOL_LABELPAD = 2
CLOL_CM = 1 / 2.54  # cm -> inches, since these figures are sized in cm


def shade_trials_clol(ax, trial_boundaries_s, type_each_trial):

    color_map = {'dark': '#969696', 'moving': 'seagreen', 'static': 'seagreen'}
    for j, ttype in enumerate(type_each_trial):
        s, e = trial_boundaries_s[j], trial_boundaries_s[j + 1]
        ax.axvspan(s, e, facecolor=color_map.get(ttype, '#969696'), alpha=0.3,
                   edgecolor='none', zorder=0)


def apply_clol_axis_style(ax, spine_x_bounds, spine_y_bounds, xticks, xticklabels,
                           yticks, yticklabels, xlim, ylim, ylabel):

    sns.despine(ax=ax, offset=5, trim=False)
    ax.tick_params(axis='y', direction='in', length=CLOL_TICK_LEN,
                    width=CLOL_SPINE_LW, pad=CLOL_TICK_PAD)
    ax.tick_params(axis='x', direction='in', length=0,
                    width=CLOL_SPINE_LW, pad=CLOL_TICK_PAD + 4)
    ax.spines['left'].set_bounds(*spine_y_bounds)
    ax.spines['bottom'].set_bounds(*spine_x_bounds)
    ax.spines['left'].set_linewidth(CLOL_SPINE_LW)
    ax.spines['bottom'].set_linewidth(CLOL_SPINE_LW)
    ax.yaxis.set_tick_params(labelsize=CLOL_FONTSIZE)
    ax.xaxis.set_tick_params(labelsize=CLOL_FONTSIZE)
    ax.set_xlim(xlim)
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels)
    ax.set_ylim(ylim)
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels)
    ax.set_ylabel(ylabel, fontsize=CLOL_FONTSIZE, labelpad=CLOL_LABELPAD, loc='center')


def plot_ma031021_clol_figure(reg_t, mean_angvel, ci_lo, ci_hi, time_each_trial,
                               moving_trial_start_s, moving_trial_end_s,
                               pattern_velocity, save_path):

    trial_boundaries_s = np.concatenate(([0], np.cumsum(time_each_trial)))

    fig = plt.figure(figsize=(12.5 * CLOL_CM, 3 * CLOL_CM))
    gs = fig.add_gridspec(nrows=1, ncols=1, left=0.15, right=0.98, top=0.9, bottom=0.3)
    ax = fig.add_subplot(gs[0, :])

    ax.fill_between(reg_t, ci_lo, ci_hi, color=CLOL_CI_COLOR, zorder=1)
    ax.plot(reg_t, mean_angvel, color='k', zorder=4, linewidth=CLOL_TRACE_LW)

    ax.plot((moving_trial_start_s, moving_trial_end_s), (pattern_velocity, pattern_velocity),
            color=CLOL_PATCOLOR, linewidth=CLOL_PATTERN_LW, zorder=5)

    shade_trials_clol(ax, trial_boundaries_s, type_each_trial)

    trial_dur_s = moving_trial_end_s - moving_trial_start_s
    scalebar_x = moving_trial_start_s + trial_dur_s / 2.0

    apply_clol_axis_style(
        ax, spine_x_bounds=(moving_trial_start_s, moving_trial_end_s),
        spine_y_bounds=(-180, 180),
        xticks=[scalebar_x], xticklabels=[f'{trial_dur_s:g} s'],
        yticks=[-180, 0, 180], yticklabels=['-180', '0', '180'],
        xlim=(trial_boundaries_s[0], trial_boundaries_s[-1]), ylim=(-300, 300),
        ylabel='Angular\nvelocity\n(deg s$^{-1}$)')

    fig.savefig(save_path, dpi=1200, transparent=True)
    plt.show()


def plot_ma031021_clol_single_trace(reg_t, trace, time_each_trial,
                                     moving_trial_start_s, moving_trial_end_s,
                                     pattern_velocity, save_path,
                                     trace_color='k', trace_lw=0.5):

    trial_boundaries_s = np.concatenate(([0], np.cumsum(time_each_trial)))

    fig = plt.figure(figsize=(13 * CLOL_CM, 3 * CLOL_CM))
    gs = fig.add_gridspec(nrows=1, ncols=1, left=0.15, right=0.98, top=0.9, bottom=0.3)
    ax = fig.add_subplot(gs[0, :])

    ax.plot(reg_t, trace, color=trace_color, linewidth=trace_lw, zorder=3)

    ax.plot((moving_trial_start_s, moving_trial_end_s), (pattern_velocity, pattern_velocity),
            color=CLOL_PATCOLOR, linewidth=CLOL_PATTERN_LW, zorder=5)

    shade_trials_clol(ax, trial_boundaries_s, type_each_trial)

    trial_dur_s = moving_trial_end_s - moving_trial_start_s
    scalebar_x = moving_trial_start_s + trial_dur_s / 2.0

    apply_clol_axis_style(
        ax, spine_x_bounds=(moving_trial_start_s, moving_trial_end_s),
        spine_y_bounds=(-180, 180),
        xticks=[scalebar_x], xticklabels=[f'{trial_dur_s:g} s'],
        yticks=[-180, 0, 180], yticklabels=['-180', '0', '180'],
        xlim=(trial_boundaries_s[0], trial_boundaries_s[-1]), ylim=(-300, 300),
        ylabel='Angular\nvelocity\n(deg s$^{-1}$)')

    fig.savefig(save_path, dpi=1200, transparent=True)
    plt.close(fig)


mean_angvel = np.nanmean(np.asarray(all_nosaccs_velos), axis=0)
ci_lo, ci_hi = get_95_confidence_intervals_mean(all_nosaccs_velos, iterations=100)

if args.general_plots:
    fig, ax = plt.subplots(figsize=(14, 7), facecolor='w', edgecolor='k')
    shade_trials(ax, all_start_times[0], all_end_times[0], type_each_trial)
    ax.fill_between(reg_t, ci_lo, ci_hi, facecolor='gray', alpha=0.2, edgecolor='none')
    ax.plot(reg_t, mean_angvel, color='k', linewidth=1.5, zorder=5)
    apply_ma_plot_style(ax, title=f'{EXP_NAME}: mean angular velocity, n={n_flies} flies')
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f'{EXP_NAME}_mean_angvel.png'), dpi=150)
    plt.show()

moving_idx = type_each_trial.index('moving')
g_t_av_f = cfg.get('g_t_av_f')
if g_t_av_f is None:
    print(f'No g_t_av_f configured for {EXP_NAME} -- skipping the clol-style '
          f'pattern-velocity figure (need it to draw the reference line).')
else:
    # fly 0's gain at the moving trial, corrected for the same direction
    # flip applied to the velocity traces in Section 14a, so the pattern
    # line matches whatever direction convention the mean trace ended up in
    raw_gain = all_gains[0][moving_idx]
    if DIRECTION_TRIAL_IDX is not None and all_gains[0][DIRECTION_TRIAL_IDX] == DIRECTION_SENTINEL:
        raw_gain = -raw_gain
    pattern_velocity = raw_gain * g_t_av_f

    # Downsample every array feeding these figures -- every Nth point,
    # taken evenly across the WHOLE trace via simple slicing (not
    # cropping any section, just lower time resolution throughout).
    ds = cfg.get('clol_downsample_factor')
    if ds is not None and ds > 1:
        reg_t_plot = reg_t[::ds]
        mean_angvel_plot = mean_angvel[::ds]
        ci_lo_plot = ci_lo[::ds]
        ci_hi_plot = ci_hi[::ds]
        all_nosaccs_velos_plot = [v[::ds] for v in all_nosaccs_velos]
        print(f'Downsampled {EXP_NAME} clol figures by factor {ds}: '
              f'{len(reg_t)} -> {len(reg_t_plot)} points')
    else:
        reg_t_plot = reg_t
        mean_angvel_plot = mean_angvel
        ci_lo_plot = ci_lo
        ci_hi_plot = ci_hi
        all_nosaccs_velos_plot = all_nosaccs_velos

    plot_ma031021_clol_figure(
        reg_t_plot, mean_angvel_plot, ci_lo_plot, ci_hi_plot, time_each_trial,
        moving_trial_start_s=all_start_times[0][moving_idx],
        moving_trial_end_s=all_end_times[0][moving_idx],
        pattern_velocity=pattern_velocity,
        save_path=os.path.join(FIG_DIR, f'{EXP_NAME}_clol_figure.pdf'),
    )
    single_trace_dir = os.path.join(FIG_DIR, f'{EXP_NAME}_single_traces')
    os.makedirs(single_trace_dir, exist_ok=True)
    for i in range(n_flies):
        fly_name = os.path.splitext(os.path.basename(datapaths[i]))[0]
        plot_ma031021_clol_single_trace(
            reg_t_plot, all_nosaccs_velos_plot[i], time_each_trial,
            moving_trial_start_s=all_start_times[0][moving_idx],
            moving_trial_end_s=all_end_times[0][moving_idx],
            pattern_velocity=pattern_velocity,
            save_path=os.path.join(single_trace_dir, f'{EXP_NAME}_clol_{fly_name}.pdf'),
        )
    print(f'Saved {n_flies} individual per-fly trace figures to {single_trace_dir}')

if args.general_plots:
    trial_means = np.full((n_flies, number_trials), np.nan)
    for i in range(n_flies):
        for j in range(number_trials):
            s, e = all_start_frames[i][j], all_end_frames[i][j]
            trial_means[i, j] = np.nanmean(all_nosaccs_velos[i][s:e])

    fig, ax = plt.subplots(figsize=(14, 7), facecolor='w', edgecolor='k')
    for j in range(number_trials):
        color, _ = trial_background_color.get(type_each_trial[j], ['gray', 0.5])
        jitter = np.random.uniform(-0.1, 0.1, n_flies)
        ax.scatter(np.full(n_flies, j) + jitter, trial_means[:, j], color=color, alpha=0.6)
        ax.scatter(j, np.nanmean(trial_means[:, j]), color='k', marker='_', s=200, zorder=5)
    ax.set_xticks(range(number_trials))
    ax.set_xticklabels([f'{i}\n{t}' for i, t in enumerate(type_each_trial)], fontsize=12)
    apply_ma_plot_style(ax, xlabel='trial',
                         title=f'{EXP_NAME}: per-trial mean angular velocity (each dot = one fly)')
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f'{EXP_NAME}_per_trial_means.png'), dpi=150)
    plt.show()


print('Done.')
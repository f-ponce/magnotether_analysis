"""
magnotether_multi_timepoint_analysis.py

Fully self-contained pipeline for  multi-timepoint
experiment (Figure 2, panel B/D): 
import raw HDF5 -> align trials -> interpolate/filter angle -> angular velocity -> saccade removal -> sort
trials by gain (positive/negative/static bias)
"""

import matplotlib
matplotlib.use('Agg')

import os
from fnmatch import fnmatch
import copy
from collections import Counter

import numpy as np
import h5py
import scipy.signal as sig
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Liberation Sans', 'DejaVu Sans']
plt.rcParams['mathtext.fontset'] = 'custom'
plt.rcParams['mathtext.rm'] = 'Arial'
plt.rcParams['mathtext.it'] = 'Arial:italic'
plt.rcParams['mathtext.bf'] = 'Arial:bold'
plt.rcParams['mathtext.cal'] = 'Arial'


# ============================================================================
# SECTION 1 -- HDF5 IMPORT
# ============================================================================

def get_topics_from_hdf5_to_dict(datapaths):
    all_ros_ts, all_ts_bag, all_elapsed_time = [], [], []
    all_trial_index, all_trial_elapsed_time = [], []
    all_panels_running, all_panels_started, all_panels_stopped = [], [], []
    all_magnotether_angle, all_magnotether_ros_tstamps, all_magnotether_bag_tstamps = [], [], []
    all_ledpanels_ros_tstamps, all_ledpanels_command = [], []
    all_ledpanels_1, all_ledpanels_2, all_ledpanels_3 = [], [], []
    all_ledpanels_4, all_ledpanels_5, all_ledpanels_6 = [], [], []

    for i in range(len(datapaths)):
        f = h5py.File(datapaths[i], "r")
        all_ros_ts.append(np.asarray(f['ros_tstamps']))
        all_ts_bag.append(np.asarray(f['tstamps']))
        all_elapsed_time.append(np.asarray(f['elapsed_time']))
        all_trial_index.append(np.asarray(f['current_trial_index']))
        all_trial_elapsed_time.append(np.asarray(f['trial_e_time']))
        all_panels_running.append(np.asarray(f['panels_action_running']))
        all_panels_started.append(np.asarray(f['panels_action_started']))
        all_panels_stopped.append(np.asarray(f['panels_action_stopped']))
        all_magnotether_angle.append(np.asarray(f['magnotether_angle']))
        all_magnotether_ros_tstamps.append(np.asarray(f['magnotether_ros_tstamps']))
        all_magnotether_bag_tstamps.append(np.asarray(f['magnotether_tstamps']))
        all_ledpanels_ros_tstamps.append(np.asarray(f['ledpanels_ros_tstamps']))
        all_ledpanels_command.append(np.asarray(f['ledpanels_panels_command']))
        all_ledpanels_1.append(np.asarray(f['ledpanels_panels_arg1']))
        all_ledpanels_2.append(np.asarray(f['ledpanels_panels_arg2']))
        all_ledpanels_3.append(np.asarray(f['ledpanels_panels_arg3']))
        all_ledpanels_4.append(np.asarray(f['ledpanels_panels_arg4']))
        all_ledpanels_5.append(np.asarray(f['ledpanels_panels_arg5']))
        all_ledpanels_6.append(np.asarray(f['ledpanels_panels_arg6']))
        f.close()

    return {
        "all_bag_ts": all_ts_bag, "all_ros_ts": all_ros_ts,
        "all_elapsed_time": all_elapsed_time, "all_trial_index": all_trial_index,
        "all_trial_elapsed_time": all_trial_elapsed_time,
        "all_panels_running": all_panels_running, "all_panels_started": all_panels_started,
        "all_panels_stopped": all_panels_stopped,
        "all_magnotether_angle": all_magnotether_angle,
        "all_magnotether_ros_tstamps": all_magnotether_ros_tstamps,
        "all_magnotether_bag_tstamps": all_magnotether_bag_tstamps,
        "all_ledpanels_1": all_ledpanels_1, "all_ledpanels_2": all_ledpanels_2,
        "all_ledpanels_3": all_ledpanels_3, "all_ledpanels_4": all_ledpanels_4,
        "all_ledpanels_5": all_ledpanels_5, "all_ledpanels_6": all_ledpanels_6,
        "all_ledpanels_command": all_ledpanels_command,
        "all_ledpanels_ros_tstamps": all_ledpanels_ros_tstamps,
    }


# ============================================================================
# SECTION 2 -- TRIAL ALIGNMENT + INTERPOLATION
# ============================================================================

def find_nearest(array, value):
    array = np.asarray(array)
    return array[(np.abs(array - value)).argmin()]


def find_nearest_idx(array, value):
    array = np.asarray(array)
    return (np.abs(array - value)).argmin()


def get_all_trial_start_n_end_times(number_trials, all_elapsed_time, all_trial_index):
    all_start_times, all_end_times = [], []
    for i in range(len(all_elapsed_time)):
        st, et = [], []
        for j in range(number_trials):
            st.append(all_elapsed_time[i][np.where(all_trial_index[i] == j)][0])
            et.append(all_elapsed_time[i][np.where(all_trial_index[i] == j)][-1])
        all_start_times.append(st)
        all_end_times.append(et)
    return all_start_times, all_end_times


def get_closest_start_n_end_times(all_start_times, all_end_times, tt):
    all_start_times_m, all_end_times_m = [], []
    for i in range(len(all_start_times)):
        stm, etm = [], []
        for j in range(len(all_start_times[0])):
            stm.append(find_nearest(tt[i], all_start_times[i][j]))
            etm.append(find_nearest(tt[i], all_end_times[i][j]))
        all_start_times_m.append(stm)
        all_end_times_m.append(etm)
    return all_start_times_m, all_end_times_m


def get_closest_start_n_end_frames(all_start_times, all_end_times, tt):
    all_start_frames_m, all_end_frames_m = [], []
    for i in range(len(all_start_times)):
        sfm, efm = [], []
        for j in range(len(all_start_times[0])):
            sfm.append(find_nearest_idx(tt[i], all_start_times[i][j]))
            efm.append(find_nearest_idx(tt[i], all_end_times[i][j]))
        all_start_frames_m.append(sfm)
        all_end_frames_m.append(efm)
    return all_start_frames_m, all_end_frames_m


def get_all_elapsed_time(my_list):
    return [my_list[i] - my_list[i][0] for i in range(len(my_list))]


def get_start_n_end_times_m(all_start_times, all_end_times, reg_t):
    all_start_times_m, all_end_times_m = [], []
    for i in range(len(all_start_times)):
        stm, etm = [], []
        for j in range(len(all_start_times[0])):
            stm.append(find_nearest(reg_t, all_start_times[i][j]))
            etm.append(find_nearest(reg_t, all_end_times[i][j]))
        all_start_times_m.append(stm)
        all_end_times_m.append(etm)
    return all_start_times_m, all_end_times_m


def get_start_n_end_frames_m(all_start_times, all_end_times, reg_t):
    all_start_frames_m, all_end_frames_m = [], []
    for i in range(len(all_start_times)):
        sfm, efm = [], []
        for j in range(len(all_start_times[0])):
            sfm.append(find_nearest_idx(reg_t, all_start_times[i][j]))
            efm.append(find_nearest_idx(reg_t, all_end_times[i][j]))
        all_start_frames_m.append(sfm)
        all_end_frames_m.append(efm)
    return all_start_frames_m, all_end_frames_m


def interpolate_within_each_trial(time_per_trial, fps, topic_start_idx, topic_end_idx,
                                   topic_tstamps, topic_values):
    reg_topic = []
    for j in range(len(time_per_trial)):
        t_trial = [0, time_per_trial[j]]
        reg_t_trial = np.linspace(t_trial[0], t_trial[-1], int(t_trial[-1] * fps))
        a, b = topic_start_idx[j], topic_end_idx[j]
        topic_trial_tstamps = topic_tstamps[a:b] - topic_tstamps[a]
        topic_unwrapped = np.rad2deg(np.unwrap(np.deg2rad(topic_values)))
        topic_trial_values = topic_unwrapped[a:b]
        f_i = interp1d(topic_trial_tstamps, topic_trial_values, bounds_error=False)
        reg_topic.append(f_i(reg_t_trial))
    return [item for sublist in reg_topic for item in sublist]


# ============================================================================
# SECTION 3 -- ANGLE FILTERING / ANGULAR VELOCITY
# ============================================================================

def filter_angles_savgol(angles_deg_uw):
    filtered_angles = sig.savgol_filter(angles_deg_uw, 17, 3, 0)
    filtered_angles_rad = np.deg2rad(filtered_angles)
    filtered_angles_wr_rad = np.arctan2(np.sin(filtered_angles_rad), np.cos(filtered_angles_rad))
    return np.rad2deg(filtered_angles_wr_rad)


def get_all_magnotether_filt_angles(all_magnotether_angles_uw):
    return [filter_angles_savgol(a) for a in all_magnotether_angles_uw]


def get_angvel(t, p, window=17, polyorder=3):
    p = p + 180.0
    p_2x = (2 * p) % 360.0
    p_2x_unwrap = np.unwrap(p_2x, discont=180.0, period=360.0)
    dp_filt = sig.savgol_filter(p_2x_unwrap, window, polyorder, 1) / 2.0
    return dp_filt, {}


def get_all_angvel(reg_t, all_magnotether_angles_exp_uw_interp):
    dt = reg_t[1] - reg_t[0]
    all_angvels = []
    for i in range(len(all_magnotether_angles_exp_uw_interp)):
        angles_rad = np.deg2rad(all_magnotether_angles_exp_uw_interp[i])
        angles_wr_rad = np.arctan2(np.sin(angles_rad), np.cos(angles_rad))
        angles_wr_deg = np.rad2deg(angles_wr_rad)
        ang_vel, _ = get_angvel(reg_t, angles_wr_deg)
        all_angvels.append(ang_vel / dt)
    return all_angvels


# ============================================================================
# SECTION 4 -- LED PANEL GAIN EXTRACTION
# ============================================================================

def get_idx_panels_commands(ledpanels_command):
    idx_pat = [i for i, x in enumerate(ledpanels_command) if x == b'set_pattern_id']
    idx_gain = [i for i, x in enumerate(ledpanels_command) if x == b'send_gain_bias']
    idx_stop = [i for i, x in enumerate(ledpanels_command) if x == b'stop']
    return idx_pat, idx_gain, idx_stop


def get_ledpanels_command_idxs(all_ledpanels_command):
    all_idx_pat, all_idx_gain, all_idx_stop = [], [], []
    for i in range(len(all_ledpanels_command)):
        p, g, s = get_idx_panels_commands(all_ledpanels_command[i])
        all_idx_pat.append(p)
        all_idx_gain.append(g)
        all_idx_stop.append(s)
    return all_idx_pat, all_idx_gain, all_idx_stop


def find_ledpanels_gains_value(all_ledpanels_1, all_idx_gain_command):
    return [[all_ledpanels_1[i][j] for j in all_idx_gain_command[i]]
            for i in range(len(all_idx_gain_command))]


def insert_dark_trial_gain(all_gains_values, dark_trials):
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
# SECTION 5 -- SACCADE DETECTION
# ============================================================================

def findSacs(headingVelo, headingVelo_sg, headingVeloThresh=60.):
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

    ang_vel = np.asarray(ang_vel, dtype=float)
    nan_mask = np.isnan(ang_vel) | np.isinf(ang_vel)
    if nan_mask.all():
        return np.full_like(ang_vel, np.nan)
    filled = ang_vel.copy()
    if nan_mask.any():
        idx = np.arange(ang_vel.size)
        filled[nan_mask] = np.interp(idx[nan_mask], idx[~nan_mask], ang_vel[~nan_mask])
    return sig.savgol_filter(filled, w, 1, 0)


def get_all_overfiltered_velos(all_velos, window):
    return [overfilter_ang_vel(v, window) for v in all_velos]


def get_all_nosacc_velos(all_velos, all_overfilt_velos, threshold):
    all_nosaccs_velos, all_saccs_lr_idx = [], []
    all_saccs_l_idx, all_saccs_r_idx, all_saccs_thresh = [], [], []
    for i in range(len(all_velos)):
        VeloThresholdDeg = np.nanstd(all_velos[i] - all_overfilt_velos[i]) * threshold
        detrended = all_velos[i] - all_overfilt_velos[i]
        velo_dt_nosaccs, saccs_lr, saccs_l, saccs_r = findSacs(detrended, all_velos[i], VeloThresholdDeg)
        velo_nosaccs = np.copy(all_velos[i])
        velo_nosaccs[np.isnan(velo_dt_nosaccs)] = np.nan
        all_nosaccs_velos.append(velo_nosaccs)
        all_saccs_lr_idx.append(saccs_lr)
        all_saccs_l_idx.append(saccs_l)
        all_saccs_r_idx.append(saccs_r)
        all_saccs_thresh.append(VeloThresholdDeg)
    return all_nosaccs_velos, all_saccs_lr_idx, all_saccs_l_idx, all_saccs_r_idx, all_saccs_thresh


def get_all_nosacc_velos_loop(all_velos, reg_t):
    all_overfilt_velos_1 = get_all_overfiltered_velos(all_velos, window=17 * 3)
    all_nosaccs_velos_1, all_saccs_idx_1, all_saccs_l_idx_1, all_saccs_r_idx_1, _ = \
        get_all_nosacc_velos(all_velos, all_overfilt_velos_1, threshold=2)

    all_nosaccs_velos_1_interp = []
    for i in range(len(all_nosaccs_velos_1)):
        v1 = all_nosaccs_velos_1[i]
        valid = ~np.isnan(v1)
        f_a = interp1d(np.array(reg_t[valid]), np.array(v1[valid]), bounds_error=False)
        all_nosaccs_velos_1_interp.append(f_a(reg_t))

    all_overfilt_velos = get_all_overfiltered_velos(all_nosaccs_velos_1_interp, window=17 * 2 + 1)
    all_nosaccs_velos_2, all_saccs_idx_2, all_saccs_l_idx_2, all_saccs_r_idx_2, _ = \
        get_all_nosacc_velos(all_nosaccs_velos_1, all_overfilt_velos, threshold=3.)

    all_saccs_idx = []
    all_nosaccs_velos = copy.deepcopy(all_velos)
    for i in range(len(all_saccs_idx_2)):
        saccs_id = all_nosaccs_velos_2[i] + all_nosaccs_velos_1[i]
        all_saccs_idx.append(saccs_id)
        idxs = np.isnan(saccs_id)
        all_nosaccs_velos[i][idxs] = np.nan

    return all_nosaccs_velos


def get_all_interp_after_saccs(all_nosaccs_velos, reg_t):
    all_interp = []
    for i in range(len(all_nosaccs_velos)):
        v1 = all_nosaccs_velos[i]
        valid = ~np.isnan(v1)
        if not valid.any():
            all_interp.append(np.full_like(v1, np.nan))
            continue
        edge_lo, edge_hi = v1[valid][0], v1[valid][-1]
        f_a = interp1d(np.array(reg_t[valid]), np.array(v1[valid]), bounds_error=False,
                        fill_value=(edge_lo, edge_hi))
        all_interp.append(f_a(reg_t))
    return all_interp


# ============================================================================
# SECTION 6 -- BOOTSTRAPPED CI + TRIAL-MEAN/DECAY-TIME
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


def get_test_trial_mean_ma081621(all_velos, all_test_trials, exp_start_frames, exp_end_frames):

    all_fly_trials = []
    for i in range(len(all_velos)):
        fly_trials = []
        for j in range(len(all_test_trials[i])):
            trial = all_test_trials[i][j]
            s = exp_start_frames[trial - 2]
            e = exp_end_frames[trial + 1]
            fly_trials.append(all_velos[i][s:e])
        all_fly_trials.append(fly_trials)

    all_len_fly_trials = []
    for i in range(len(all_fly_trials)):
        for j in range(len(all_fly_trials[i])):
            all_len_fly_trials.append(len(all_fly_trials[i][j]))
    smallest_trial_fly = min(all_len_fly_trials)

    all_fly_trials_n = []
    for i in range(len(all_fly_trials)):
        fly_trials_n = [all_fly_trials[i][j][0:smallest_trial_fly] for j in range(len(all_fly_trials[i]))]
        all_fly_trials_n.append(np.nanmean(fly_trials_n, axis=0))

        mean_y = np.nanmean(all_fly_trials_n, axis=0)
        b, a = sig.butter(3, 0.05)
        mean_y = sig.filtfilt(b, a, mean_y)
        baseline_shift = np.mean(mean_y[0:1800])
        mean_y -= baseline_shift

    trial_median = np.nanmean(np.asarray(all_fly_trials_n), axis=0)
    ci = get_95_confidence_intervals_mean(all_fly_trials_n, iterations=100)
    return trial_median, ci


def get_all_decay_times(all_velos, test_trials, exp_start_frames, exp_end_frames, at_t, fps):

    all_drop_times = []
    for i in range(len(all_velos)):
        fly_drop_times = []
        for j in range(len(test_trials[i])):
            trial = test_trials[i][j]
            s = exp_start_frames[trial + 1]
            e = exp_end_frames[trial + 1]
            v = all_velos[i][s:e]
            drop_v = np.nanmean(v[at_t * fps - fps:(at_t + 10) * fps + fps])
            fly_drop_times.append(drop_v)
        all_drop_times.append(np.nanmean(fly_drop_times))
    return all_drop_times


# ============================================================================
# SECTION 7 -- FINAL-FIGURE STYLE CONSTANTS
# ============================================================================

fs = 8
cm = 1 / 2.54
lw = 1.0
tlw = 0.5
tlw_decay = 0.7
p_lw = 1.0
patcolor = '#31a354'
tml = 3
tpd = 2
lbpd = 2


# ----------------------------------------------------------------------------
# The per-timepoint control figure 
# ----------------------------------------------------------------------------

def set_pattern_vels(ax, exp_s):

    ax.plot((60, 90), (0, 0), color=patcolor, linewidth=p_lw, zorder=5)
    ax.plot((90, 90), (0, 180), color=patcolor, linewidth=p_lw, zorder=5)
    ax.plot((90, 90 + exp_s), (180, 180), color=patcolor, linewidth=p_lw, zorder=5)
    ax.plot((90, 90), (-180, 0), color=patcolor, linewidth=p_lw, zorder=5)
    ax.plot((90, 90 + exp_s), (-180, -180), color=patcolor, linewidth=p_lw, zorder=5)


def set_pattern_vels2(ax, exp_s):

    ax.plot((60, 90), (0, 0), color=patcolor, linewidth=lw, zorder=5)
    ax.plot((90, 90 + exp_s), (0, 0), color=patcolor, linewidth=p_lw, zorder=5)


def set_axes_colors(ax, exp_s):

    ax.axvspan(0, 60, facecolor='#969696', alpha=0.3, edgecolor='none')
    ax.axvspan(60, 90 + exp_s, facecolor='seagreen', alpha=0.3, edgecolor='none')
    ax.axvspan(90 + exp_s, 90 + exp_s + 60, facecolor='#969696', alpha=0.3, edgecolor='none')


def set_axes_params_angvel_t(ax, exp_s, fs=fs, lw=lw):

    sns.despine(ax=ax, offset=5, trim=False)
    ax.tick_params(axis='y', direction='in', length=0, width=0)
    ax.tick_params(axis='x', direction='in', length=0, width=0)
    txlim = 60 + 30 + 60 + exp_s
    ax.spines['left'].set_bounds(-180, 180)
    ax.spines['left'].set_linewidth(0)
    ax.spines['bottom'].set_linewidth(0)
    ax.yaxis.set_tick_params(labelsize=fs)
    ax.xaxis.set_tick_params(labelsize=fs)
    ax.set_xlim([0, txlim])
    ax.set_xticks([])
    ax.set_xticklabels([])
    ax.set_ylim([-300, 300])
    ax.set_yticks([])
    ax.set_yticklabels([])
    title_x = (90 + exp_s / 2) / txlim
    ax.set_title(f'{exp_s} s', size=fs, x=title_x, y=0.92)


def set_axes_params_angvel_c(ax, exp_s, fs=fs, lw=lw):

    sns.despine(ax=ax, offset=5, trim=False)
    ax.tick_params(axis='y', direction='in', length=tml, width=lw, pad=tpd)
    ax.tick_params(axis='x', direction='in', length=0, width=0)
    txlim = 60 + 30 + 60 + exp_s
    ax.spines['left'].set_bounds(-180, 180)
    ax.spines['bottom'].set_bounds(0, 60)
    ax.spines['left'].set_linewidth(lw)
    ax.spines['bottom'].set_linewidth(lw)
    ax.yaxis.set_tick_params(labelsize=fs)
    ax.xaxis.set_tick_params(labelsize=fs)
    ax.set_xlim([0, txlim])
    ax.set_xticks([])
    ax.set_xticklabels([])
    ax.set_ylim([-300, 300])
    ax.set_yticks([-180, 0, 180])
    ax.set_yticklabels(['-180', '0', '180'])
    ax.set_xlabel('60 s', fontsize=fs, labelpad=lbpd)
    scalebar_label_x = 30 / txlim
    ax.xaxis.set_label_coords(scalebar_label_x, -0.17)
    ax.set_ylabel('Angular\nvelocity\n(deg s$^{-1}$)', fontsize=fs, labelpad=lbpd, loc='center')
    title_x = (90 + exp_s / 2) / txlim
    ax.set_title(f'{exp_s} s', size=fs, x=title_x, y=0.92)


def plot_medang_dur_sd_control(test_trials_mmeans, test_trials_ci_95s,
                                control_trials_mmeans, control_trials_ci_95s, exp_s, save_dir):

    fig = plt.figure(figsize=(12.5 * cm, 3 * cm))
    gs = gridspec.GridSpec(nrows=1, ncols=2, left=0.145, right=0.98, top=0.86, bottom=0.2, wspace=0.06)

    axs_1 = fig.add_subplot(gs[0, 1])
    test_time1 = np.linspace(0, (120 + 30 + exp_s), (120 + 30 + exp_s) * 30)
    test_time = test_time1[:-1]

    for ct in range(len(control_trials_mmeans)):
        axs_1.plot(test_time, control_trials_mmeans[ct], color='k', zorder=2, linewidth=tlw)
        axs_1.fill_between(test_time, control_trials_ci_95s[ct][0], control_trials_ci_95s[ct][1], color='#969696')

    set_pattern_vels2(axs_1, exp_s)
    set_axes_params_angvel_t(axs_1, exp_s)
    set_axes_colors(axs_1, exp_s)

    axs = fig.add_subplot(gs[0, 0])
    for tt in range(len(test_trials_mmeans)):
        axs.plot(test_time, test_trials_mmeans[tt], color='k', zorder=2, linewidth=tlw)
        axs.fill_between(test_time, test_trials_ci_95s[tt][0], test_trials_ci_95s[tt][1], color='#969696')

    set_pattern_vels(axs, exp_s)
    set_axes_params_angvel_c(axs, exp_s)
    set_axes_colors(axs, exp_s)

    fig.savefig(os.path.join(save_dir, f'ang_vel_control_trials_{exp_s}.pdf'), dpi=1200, transparent=True)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Cross-timepoint comparison figures 
# ----------------------------------------------------------------------------

def set_axes_params_decay_angvel(ax, secs_pre, fs=fs, lw=lw):
    sns.despine(ax=ax, offset=5, trim=False)
    ax.tick_params(axis='y', direction='in', length=tml, width=lw, pad=tpd)
    ax.tick_params(axis='x', direction='in', length=tml, width=lw, pad=tpd)
    ax.spines['left'].set_bounds(0, 220)
    ax.spines['bottom'].set_bounds(secs_pre, 60 + secs_pre)
    ax.spines['left'].set_linewidth(lw)
    ax.spines['bottom'].set_linewidth(lw)
    ax.yaxis.set_tick_params(labelsize=fs)
    ax.xaxis.set_tick_params(labelsize=fs)
    ax.set_xlim([0, 60 + secs_pre])
    ax.set_xticks([secs_pre, 60 + secs_pre])
    ax.set_xticklabels(['0', '60'])
    ax.axvspan(0, 2, facecolor='seagreen', alpha=0.3, edgecolor='none')
    ax.axvspan(2, 60 + secs_pre, facecolor='#969696', alpha=0.3, edgecolor='none')
    ax.set_ylim([0, 250])
    ax.set_yticks([0, 180, 220])
    ax.set_yticklabels(['0', '180', '220'])
    ax.set_xlabel('Time (s)', fontsize=fs, labelpad=lbpd)
    ax.set_ylabel('Ang vel\n(deg s$^{-1}$)', fontsize=fs, labelpad=lbpd, loc='center')


def set_bkg_box(ax):

    ax.axvline(x=52, color='gray', linestyle='dotted', linewidth=0.8, zorder=15)


def set_axes_params_decay_times(ax, fs=fs, lw=lw):
    sns.despine(ax=ax, offset=5, trim=False)
    ax.tick_params(axis='y', direction='in', length=tml, width=lw, pad=tpd)
    ax.tick_params(axis='x', direction='in', length=tml, width=lw, pad=tpd)
    ax.spines['left'].set_bounds(0, 220)
    ax.spines['bottom'].set_bounds(1, 80)
    ax.spines['left'].set_linewidth(lw)
    ax.spines['bottom'].set_linewidth(lw)
    ax.yaxis.set_tick_params(labelsize=fs)
    ax.xaxis.set_tick_params(labelsize=fs)
    ax.set_xlim([-1, 85])
    ax.set_xticks([1, 10, 20, 30, 40, 50, 60, 70, 80])
    ax.set_xticklabels(['3', '10', '30', '45', '60', '80', '90', '100', '180'])
    ax.set_ylim([0, 250])
    ax.set_yticks([0, 180, 220])
    ax.set_yticklabels(['0', '180', '220'])
    ax.set_xlabel('Bias duration (s)', fontsize=fs, labelpad=lbpd, loc='center')


def plot_exp_decay_traces(all_processed_data, colors, save_dir):

    fig = plt.figure(figsize=(5.5 * cm, 5 * cm))
    gs = gridspec.GridSpec(nrows=1, ncols=1, left=0.31, right=0.94, top=0.94, bottom=0.2)
    ax0 = fig.add_subplot(gs[0, 0])

    secs_pre = 2
    t = None
    for i in range(len(all_processed_data)):
        exp_mm = all_processed_data[i]["test_trials_pool_mmean"][-1840:-1]
        t = all_processed_data[i]["reg_t"][0:len(exp_mm)]
        ax0.plot(t, overfilter_ang_vel(exp_mm, 17 * 1), c=colors[i], linewidth=tlw_decay)

    ax0.plot((t[0], t[-1]), (184.6, 184.6), color=patcolor, linewidth=p_lw, zorder=10)
    set_axes_params_decay_angvel(ax0, secs_pre)
    set_bkg_box(ax0)

    fig.savefig(os.path.join(save_dir, 'decay_traces.pdf'), dpi=1200, transparent=True)
    plt.close(fig)


def plot_exp_decay_times(all_processed_data, colors, all_mtests, ts, save_dir):

    fig = plt.figure(figsize=(7.0 * cm, 6.3 * cm))
    gs = gridspec.GridSpec(nrows=1, ncols=1, left=0.12, right=0.98, top=0.98, bottom=0.2)
    ax0 = fig.add_subplot(gs[0, 0])

    for i in range(len(all_processed_data)):
        test1 = all_processed_data[i]["test_trials_decayt_50"][0]
        test2 = all_processed_data[i]["test_trials_decayt_50"][1]
        tests = all_mtests[i]

        mtest1, mtest2 = np.mean(test1), np.mean(test2)
        mtest = np.mean([mtest1, mtest2])

        randnums = np.random.uniform(ts[i] - 0.5, ts[i] + 0.5, size=len(tests))
        ax0.scatter(randnums, tests, color=colors[i], alpha=0.6, s=15, edgecolors=colors[i])
        ax0.scatter(ts[i] + 3, mtest, color=colors[i], s=15, marker='_')
        ci_t = get_95_confidence_intervals_mean(tests, iterations=100)
        ax0.plot((ts[i] + 3, ts[i] + 3), (ci_t[0], ci_t[1]), color=colors[i], zorder=100)

    ax0.plot((3, 80), (184.6, 184.6), color=patcolor, linewidth=p_lw, zorder=0)
    set_axes_params_decay_times(ax0)

    fig.savefig(os.path.join(save_dir, 'decay_times.pdf'), dpi=1200, transparent=True)
    plt.close(fig)


# ============================================================================
# SECTION 8 -- CONFIG
# ============================================================================

ROOT_DIR = '/Users/fponce/flytrim_paper_2025/data_and_code/raw_data_figure_2/panel_B_D'
OUT_DIR = os.path.join(ROOT_DIR, 'figures')
os.makedirs(OUT_DIR, exist_ok=True)
PER_TIMEPOINT_DIR = os.path.join(OUT_DIR, 'per_timepoint')
os.makedirs(PER_TIMEPOINT_DIR, exist_ok=True)

TIMEPOINTS = [3, 10, 30, 40, 60, 80, 90, 100, 180]
COLORS =  ['#fdca26', '#fb9f3a', '#ed7953', '#d8576b', '#bd3786', '#9c179e', '#7201a8', '#46039f', '#0d0887']
TS = [1, 10, 20, 30, 40, 50, 60, 70, 80]   # x positions for decay-times scatter
EXPECTED_FPS = 30
TSTAMP_KEY = 'all_magnotether_bag_tstamps'   # confirmed from MA_import_n_process_data_MA_081621_v2.py


def build_trial_structure(exp_s):
    """Exact port of MA_081621's trial structure from
    MA_import_n_process_data_MA_081621_v2.py, parameterized by exp_s."""
    time_each_trial = [60] + [30, 60, 30, exp_s, 60] * 6
    type_each_trial = ['dark'] + ['static', 'dark', 'static', 'moving', 'dark'] * 6
    return time_each_trial, type_each_trial


# ============================================================================
# SECTION 9 -- PER-TIMEPOINT PIPELINE
# ============================================================================

def process_one_timepoint(exp_s):
    print(f'\n=== Processing timepoint exp_s={exp_s}s ===')
    dataDir = os.path.join(ROOT_DIR, f'data_{exp_s}s')

    datapaths = []
    for path, subdirs, files in os.walk(dataDir):
        for name in files:
            if fnmatch(name, '*.hdf5'):
                datapaths.append(os.path.join(path, name))
    print(f'{len(datapaths)} hdf5 files found in {dataDir}')
    if len(datapaths) == 0:
        print(f'WARNING: no data for exp_s={exp_s}s -- skipping this timepoint entirely.')
        return None

    n_flies = len(datapaths)
    time_each_trial, type_each_trial = build_trial_structure(exp_s)
    number_trials = len(time_each_trial)
    experiment_time = int(np.sum(time_each_trial))
    dark_trials = [i for i, x in enumerate(type_each_trial) if x == 'dark']

    all_rostopics_rawdata = get_topics_from_hdf5_to_dict(datapaths)
    all_trial_index = all_rostopics_rawdata['all_trial_index']
    all_ros_ts = all_rostopics_rawdata['all_ros_ts']
    all_magnotether_tstamps = all_rostopics_rawdata[TSTAMP_KEY]
    all_magnotether_angle = all_rostopics_rawdata['all_magnotether_angle']
    all_ledpanels_command = all_rostopics_rawdata['all_ledpanels_command']
    all_ledpanels_1 = all_rostopics_rawdata['all_ledpanels_1']

    all_start_times_ma, all_end_times_ma = get_all_trial_start_n_end_times(
        number_trials, all_ros_ts, all_trial_index)
    all_start_times_m, all_end_times_m = get_closest_start_n_end_times(
        all_start_times_ma, all_end_times_ma, all_magnotether_tstamps)
    all_start_frames_m, all_end_frames_m = get_closest_start_n_end_frames(
        all_start_times_ma, all_end_times_ma, all_magnotether_tstamps)

    reg_t = np.linspace(0, experiment_time, experiment_time * EXPECTED_FPS)

    all_angles_uw_interp = []
    for i in range(n_flies):
        interp_angles = interpolate_within_each_trial(
            time_each_trial, EXPECTED_FPS, all_start_frames_m[i], all_end_frames_m[i],
            all_magnotether_tstamps[i], all_magnotether_angle[i])
        all_angles_uw_interp.append(interp_angles)

    all_angles_uw_interp_reg = []
    for i in range(n_flies):
        interp_angles = np.asarray(all_angles_uw_interp[i])
        valid = ~np.isnan(interp_angles)
        if not valid.any():
            raise ValueError(f'Fly {i} ({datapaths[i]}) has no valid angle data.')
        edge_lo, edge_hi = interp_angles[valid][0], interp_angles[valid][-1]
        f_i = interp1d(reg_t[valid], interp_angles[valid], bounds_error=False,
                        fill_value=(edge_lo, edge_hi))
        all_angles_uw_interp_reg.append(f_i(reg_t))

    all_angvelos = get_all_angvel(reg_t, all_angles_uw_interp_reg)

    exp_start_frames_arr = np.concatenate(
        ([0], np.cumsum(time_each_trial[:-1]) * EXPECTED_FPS)).astype(int)
    exp_end_frames_arr = ((np.cumsum(time_each_trial) * EXPECTED_FPS) - 1).astype(int)

    all_start_times_m_e, all_end_times_m_e = [], []
    for i in range(n_flies):
        all_start_times_m_e.append([reg_t[f] for f in exp_start_frames_arr])
        all_end_times_m_e.append([reg_t[f] for f in exp_end_frames_arr])
    all_start_frames, all_end_frames = get_start_n_end_frames_m(
        all_start_times_m_e, all_end_times_m_e, reg_t)

    all_gains = get_ledpanels_gains(all_ledpanels_command, all_ledpanels_1, dark_trials)


    exp_start_frames, exp_end_frames = [], []
    for j in range(len(all_start_frames[0])):
        s_freq = Counter([all_start_frames[i][j] for i in range(n_flies)])
        e_freq = Counter([all_end_frames[i][j] for i in range(n_flies)])
        exp_start_frames.append(s_freq.most_common()[0][0])
        exp_end_frames.append(e_freq.most_common()[0][0])

    all_nosaccs_velos_2 = get_all_nosacc_velos_loop(all_angvelos, reg_t)
    all_nosaccs_velos = get_all_interp_after_saccs(all_nosaccs_velos_2, reg_t)

    # --- sort moving trials by gain into positive/negative/static bias ----
    bias_trials = [i for i, x in enumerate(type_each_trial) if x == 'moving']
    all_posgain_bias_trials, all_neggain_bias_trials, all_static_bias_trials = [], [], []
    for i in range(n_flies):
        mt = np.array(bias_trials)
        gains_test_trials = np.array(all_gains[i])[mt]
        all_posgain_bias_trials.append(mt[np.where(gains_test_trials == 100)[0]].tolist())
        all_neggain_bias_trials.append(mt[np.where(gains_test_trials == -100)[0]].tolist())
        all_static_bias_trials.append(mt[np.where(gains_test_trials == 0)[0]].tolist())

    test_trials_list = [all_posgain_bias_trials, all_neggain_bias_trials]
    test_trials_mmeans, test_trials_ci_95s = [], []
    for test_trials in test_trials_list:
        mm, ci = get_test_trial_mean_ma081621(all_nosaccs_velos, test_trials, exp_start_frames, exp_end_frames)
        test_trials_mmeans.append(mm)
        test_trials_ci_95s.append(ci)

    # --- control trials (static/0-gain) --
    control_trials_list = [all_static_bias_trials]
    control_trials_mmeans, control_trials_ci_95s = [], []
    for control_trials in control_trials_list:
        mm, ci = get_test_trial_mean_ma081621(all_nosaccs_velos, control_trials, exp_start_frames, exp_end_frames)
        control_trials_mmeans.append(mm)
        control_trials_ci_95s.append(ci)

    # --- per-timepoint figure --
    os.makedirs(PER_TIMEPOINT_DIR, exist_ok=True)
    plot_medang_dur_sd_control(test_trials_mmeans, test_trials_ci_95s,
                                control_trials_mmeans, control_trials_ci_95s, exp_s, PER_TIMEPOINT_DIR)

    # --- pool pos+neg (sign-flipping positive trials) for decay_traces/decay_times --
    test_trials_list_p = []
    for i in range(n_flies):
        test_trials_list_p.append([
            all_posgain_bias_trials[i][0], all_posgain_bias_trials[i][1],
            all_neggain_bias_trials[i][0], all_neggain_bias_trials[i][1],
        ])

    all_nosaccs_velos_absv = copy.deepcopy(all_nosaccs_velos)
    for i in range(n_flies):
        for j in range(len(all_posgain_bias_trials[i])):
            trial = all_posgain_bias_trials[i][j]
            s = exp_start_frames[trial]
            e = exp_end_frames[trial + 1]
            all_nosaccs_velos_absv[i][s:e] = all_nosaccs_velos_absv[i][s:e] * -1

    mm_p, ci_95_p = get_test_trial_mean_ma081621(
        all_nosaccs_velos_absv, test_trials_list_p, exp_start_frames, exp_end_frames)

    # --- decay times (30s and 50s post-trial velocity) for pos/neg/static --
    decayt_posgain_30 = get_all_decay_times(all_nosaccs_velos_absv, all_posgain_bias_trials,
                                             exp_start_frames, exp_end_frames, 30, EXPECTED_FPS)
    decayt_posgain_50 = get_all_decay_times(all_nosaccs_velos_absv, all_posgain_bias_trials,
                                             exp_start_frames, exp_end_frames, 50, EXPECTED_FPS)
    decayt_neggain_30 = get_all_decay_times(all_nosaccs_velos_absv, all_neggain_bias_trials,
                                             exp_start_frames, exp_end_frames, 30, EXPECTED_FPS)
    decayt_neggain_50 = get_all_decay_times(all_nosaccs_velos_absv, all_neggain_bias_trials,
                                             exp_start_frames, exp_end_frames, 50, EXPECTED_FPS)
    decayt_static_30 = get_all_decay_times(all_nosaccs_velos_absv, all_static_bias_trials,
                                            exp_start_frames, exp_end_frames, 30, EXPECTED_FPS)
    decayt_static_50 = get_all_decay_times(all_nosaccs_velos_absv, all_static_bias_trials,
                                            exp_start_frames, exp_end_frames, 50, EXPECTED_FPS)

    return {
        "experiment_name": f'MA_081621_{exp_s}s',
        "type_each_trial": type_each_trial,
        "datapaths": datapaths,
        "reg_t": reg_t,
        "test_trials_mmeans": test_trials_mmeans,
        "test_trials_ci_95s": test_trials_ci_95s,
        "control_trials_mmeans": control_trials_mmeans,
        "control_trials_ci_95s": control_trials_ci_95s,
        "test_trials_pool_mmean": mm_p,
        "test_trials_pool_ci_95": ci_95_p,
        "test_trials_decayt_30": [decayt_posgain_30, decayt_neggain_30, decayt_static_30],
        "test_trials_decayt_50": [decayt_posgain_50, decayt_neggain_50, decayt_static_50],
    }


# ============================================================================
# SECTION 10 -- RUN ALL TIMEPOINTS
# ============================================================================

if __name__ == '__main__':
    all_processed_data = []
    used_colors = []
    used_timepoints = []

    for exp_s, color in zip(TIMEPOINTS, COLORS):
        result = process_one_timepoint(exp_s)
        if result is not None:
            all_processed_data.append(result)
            used_colors.append(color)
            used_timepoints.append(exp_s)

    if len(all_processed_data) == 0:
        raise RuntimeError('No data')

    all_mtests = []
    for i in range(len(all_processed_data)):
        test1 = all_processed_data[i]["test_trials_decayt_50"][0]
        test2 = all_processed_data[i]["test_trials_decayt_50"][1]
        all_mtests.append([np.mean([test1[j], test2[j]]) for j in range(len(test1))])

    used_ts = [TS[TIMEPOINTS.index(tp)] for tp in used_timepoints]

    plot_exp_decay_traces(all_processed_data, used_colors, OUT_DIR)
    plot_exp_decay_times(all_processed_data, used_colors, all_mtests, used_ts, OUT_DIR)

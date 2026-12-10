# File: parameterization_testing.py
# Author: Jacob Dennon
# Date: December 3rd, 2026
# Description: Testing for parameterization functions.
import OFDM
import parameterization
import numpy as np
import matplotlib.pyplot as plt
import channel
import math

################################################################################
## Helpers
################################################################################
def make_frame(N, K, CP, M, sps, snr_db=None, pilot_mode="random", seed=0):
	"""Return (rx frame, ground-truth info)."""
	frame, info = OFDM.get_OFDM_frame(N, K, CP, M, sps=sps,
		pilot_mode=pilot_mode, rng=seed, return_info=True)
	if snr_db is not None:
		frame = channel.AWGN_channel(frame, snr_db)
	return frame, info

# same as above, but with fixed pilots for each OFDM symbol
def make_frame_fixed(N, K, CP, M, sps, snr_db=None, pilot_mode="fixed", seed=0):
	"""Return (rx frame, ground-truth info)."""
	frame, info = OFDM.get_OFDM_frame(N, K, CP, M, sps=sps,
		pilot_mode=pilot_mode, rng=seed, return_info=True)
	if snr_db is not None:
		frame = channel.AWGN_channel(frame, snr_db)
	return frame, info

def theoretical_autocorrelation(info, max_tau):
	"""Expected R(tau) for random data/pilots (see header)."""
	K, Nf, Ns = info["K"], info["fft_len"], info["symbol_len"]
	active = np.concatenate((info["idx_data"], info["idx_pilots"]))
	k = np.where(active >= K // 2, active - K, active)	# signed bin index
	tau = np.arange(max_tau)
	D = np.exp(2j * np.pi * np.outer(tau, k) / Nf).mean(axis=1)
	return D * np.clip(1 - tau / Ns, 0, None)

def width_threshold(R, frac=0.1):
	"""Original idea: first lag where |R| <= frac * |R(0)|.
	Biased by noise: R(0) includes the noise power."""
	a = np.abs(R)
	return int(np.argmax(a <= frac * a[0]))

def width_first_null(R):
	"""First local minimum of |R| for tau >= 1. Scale free and ignores R(0),
	so the noise spike does not move it."""
	a = np.abs(R)
	return int(np.argmax(a[1:-1] < a[2:])) + 1

def nth_null(R, n):
	"""
	Lag of the n-th null (local minimum) of |R| for tau >= 1. n = 1 gives the
	same result as width_first_null. Like it, R(0) is ignored, so the noise
	spike does not move it. Raises ValueError if R has fewer than n nulls,
	so pass enough lags (the m-th null is near m * Nf / n_active).
	"""
	a = np.abs(R)
	# tau is a local minimum if a[tau-1] > a[tau] <= a[tau+1]
	mins = np.flatnonzero((a[1:-1] < a[:-2]) & (a[1:-1] <= a[2:])) + 1
	if len(mins) < n:
		raise ValueError(f"only {len(mins)} nulls in {len(a)} lags, need {n}")
	return int(mins[n - 1])

def find_peaks(a, min_height, min_sep, tau_start=1):
	"""
	Indices of local maxima of a[tau] for tau >= tau_start, keeping only peaks
	>= min_height and, within any min_sep window, only the tallest one (so the
	Dirichlet sidelobes around a big peak are not reported as separate peaks).
	Returned in increasing tau.
	"""
	a = np.asarray(a)
	loc = np.flatnonzero((a[1:-1] > a[:-2]) & (a[1:-1] >= a[2:])) + 1
	loc = loc[(loc >= tau_start) & (a[loc] >= min_height)]
	keep = []
	for i in loc[np.argsort(-a[loc])]:	# tallest first
		if all(abs(i - j) > min_sep for j in keep):
			keep.append(int(i))
	return np.array(sorted(keep), dtype=int)

def nearest_multiple(tau, period):
	"""(m, tau - m*period) for the multiple m*period closest to tau."""
	m = int(round(tau / period))
	return m, tau - m * period

def true_width(info):
	"""First null of the noiseless theoretical curve."""
	return width_first_null(theoretical_autocorrelation(info, 4 * info["fft_len"] // info["K"] + 4))

# Default frame
N = 1000
K = 64
CP = 0.25
M = 4
sps = 10
max_tau = 2000	# > symbol length, so the CP peak shows up in the plots

################################################################################
## Test 1: noiseless correlation width vs theory
################################################################################
frame, info = make_frame(N, K, CP, M, sps)
R = parameterization.cyclic_autocorrelation(frame, max_tau)
R_th = theoretical_autocorrelation(info, max_tau)

w_true = true_width(info)
w_thr = width_threshold(R)
# w_null = width_first_null(R)
w_null = nth_null(R, 4)
err = np.max(np.abs(R[:info["symbol_len"]] - R_th[:info["symbol_len"]]))

print("Test 1: noiseless")
print(f"  max |R - R_theory| over one symbol: {err:.4f}")
print(f"  true width {w_true}, 10% threshold {w_thr}, first null {w_null}")
assert err < 0.02, "estimated autocorrelation does not match theory"
# assert w_null == w_true

fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(9, 7))
# fig.suptitle(f"Test 1: |R(tau)|, alpha = 0, sps = {sps}, noiseless")
for ax, lim in ((ax0, max_tau), (ax1, 6 * w_true)):
	ax.plot(np.abs(R[:lim]))
	# ax.plot(np.abs(R_th[:lim]), "--", label="theory")
	ax.axvline(w_thr, color="tab:orange", ls=":", label=f"10% threshold: {w_thr}")
	ax.axvline(w_null, color="tab:red", label=f"fourth null: {w_null}")
	ax.set_xlabel("tau [samples]")
	ax.set_ylabel("C[0, tau]")
	ax.grid(True)
ax0.axvline(info["fft_len"], color="k", alpha=0.3, label=f"Nu = {info['fft_len']}")
ax0.legend()
fig.tight_layout()

################################################################################
## Test 2: correlation width vs SNR
################################################################################
# Noise adds sigma^2 to R(0) only. The threshold rule scales with R(0), so its
# width shrinks as SNR drops; the first-null rule should not move.
snrs = [30, 10, 3, 0, -5, -10]
print("\nTest 2: width vs SNR (true width %d)" % w_true)
print("  SNR [dB] | 10% thr | first null")

fig, ax = plt.subplots(figsize=(9, 4))
for snr in snrs:
	y, _ = make_frame(N, K, CP, M, sps, snr_db=snr, seed=1)
	R = parameterization.cyclic_autocorrelation(y, 6 * w_true)
	w_thr, w_null = width_threshold(R), width_first_null(R)
	print(f"  {snr:8d} | {w_thr:7d} | {w_null:10d}")
	ax.plot(np.abs(R) / np.abs(R[1]), label=f"SNR {snr} dB")
assert w_null == w_true, "first null moved under noise"

ax.set_title("Test 2: |R(tau)| / |R(1)| vs SNR (only tau = 0 changes)")
ax.set_xlabel("tau [samples]")
ax.set_ylim(0, 1.5)
ax.grid(True)
ax.legend()
fig.tight_layout()

################################################################################
## Test 3: correlation width vs oversampling
################################################################################
# Width should be ~ Nf / n_active = sps * K / n_active.
print("\nTest 3: width vs sps (SNR 0 dB)")
print("  sps | true | 10% thr | first null")
for s in [1, 2, 4, 8, 10, 16]:
	y, inf = make_frame(200, K, CP, M, s, snr_db=0, seed=2)
	R = parameterization.cyclic_autocorrelation(y, 8 * s + 4)
	wt = true_width(inf)
	print(f"  {s:3d} | {wt:4d} | {width_threshold(R):7d} | {width_first_null(R):10d}")
	assert abs(width_first_null(R) - wt) <= 1

################################################################################
## Test 4: is the width a good tau_min for the useful-length search?
################################################################################
# What actually matters: does argmax_{tau >= tau_min} |R(tau)| land on Nf?
# The Dirichlet sidelobes decay only like 1/(pi m), and the first one (~0.22)
# is taller than the CP peak (Ncp/Ns = 0.2 for CP = 1/4). So tau_min = width
# is NOT enough, and short CPs need tau_min further out. Fixed pilots repeat
# every symbol and add a peak at Ns, which can beat the CP peak at Nf.
print("\nTest 4: argmax_{tau >= c * width} |R| == Nf (+-1) ?  (SNR 0 dB, sps = %d)" % sps)
mults = [1, 2, 4, 8]
print("  pilots | CP     | " + " | ".join(f"c={c}" for c in mults))
for pilot_mode in ["random", "fixed"]:
	for cp in [1/4, 1/8, 1/16]:
		y, inf = make_frame(300, K, cp, M, sps, snr_db=0, pilot_mode=pilot_mode, seed=3)
		Nf, Ns = inf["fft_len"], inf["symbol_len"]
		R = np.abs(parameterization.cyclic_autocorrelation(y, 2 * Ns))
		w = width_first_null(R)
		cells = []
		for c in mults:
			tau_min = c * w
			Nu_hat = tau_min + int(np.argmax(R[tau_min:]))
			cells.append(f"{'ok ' if abs(Nu_hat - Nf) <= 1 else 'BAD'} {Nu_hat:4d}")
		print(f"  {pilot_mode:6s} | {cp:.4f} | " + " | ".join(cells))


################################################################################
## Test 5: noiseless correlation width vs theory
################################################################################
# We've seen that having fixed pilots can result in "false" peaks in the cyclic
# correlation of the OFDM frame. This will mess up the useful symbol length
# estimation. I'm curious to see how the fixed pilots show up in the correlation
# curve.
#
# We should see strong peaks at multiples of Ns = Nu(1 + CP)
# Nu = K * sps
# Frame and correlation
#
# After testing, we found sub pilot peaks, which occur at Nf / pilot spacing (4).

frame, info = make_frame_fixed(N, K, CP, M, sps)
R = parameterization.cyclic_autocorrelation(frame, max_tau)
w_true = true_width(info)

# Find the pilot peaks, sub pilot peaks, and useful symbol peaks
pilot_peaks = np.arange(1,3) * info["symbol_len"]
subpilot_peaks = np.arange(1, math.floor(max_tau/(info["fft_len"]/4))) * info["fft_len"] / 4
nf_peaks = np.arange(1, 3) * info["fft_len"]

print("\nTest 5: Fixed Pilots")
# Collect every peak past the main lobe and its first few sidelobes, then label
# it against the candidate periods. Besides Nf (CP) and Ns (pilots repeating
# every symbol), a pilot on every pilot_spacing-th subcarrier makes the pilot
# waveform almost periodic in Nf / pilot_spacing. "Almost", because the comb
# spacing is 5 bins instead of 4 across the DC null, which shifts those peaks a
# few samples off the exact multiples.
pilot_spacing = 4	# OFDM.get_OFDM_frame default
Nf, Ns = info["fft_len"], info["symbol_len"]
Np = Nf // pilot_spacing
a = np.abs(R)
# peaks = find_peaks(a, min_height=0.02, min_sep=5 * w_true, tau_start=5 * w_true)

# print(f"  Nf = {Nf}, Ns = {Ns}, Nf/pilot_spacing = {Np}")
# print("   tau | |R(tau)| | nearest m*Nf | nearest m*Ns | nearest m*Nf/ps")
# for p in peaks:
# 	cols = []
# 	for period in (Nf, Ns, Np):
# 		m, off = nearest_multiple(p, period)
# 		cols.append(f"{m:2d} {off:+5d}")
# 	print(f"  {p:4d} | {a[p]:8.3f} | " + " | ".join(f"{c:>12s}" for c in cols))

# plot stuff
fig, ax = plt.subplots(figsize=(9, 7))
# fig.suptitle(f"Test 5: fixed pilots, sps = {sps}, noiseless")
ax.plot(np.abs(R[:max_tau]))
ax.set_xlabel("tau [samples]")
ax.set_ylabel("C[0, tau]")
ax.grid(True)
ax.vlines(nf_peaks, np.min(R), np.max(R), color="red", label="useful symbol peaks")
ax.vlines(pilot_peaks, np.min(R), np.max(R),color = 'orange', label='pilot peaks')
ax.vlines(subpilot_peaks, np.min(R) / 2, np.max(R) / 2,color = 'blue', label='sub-pilot peaks')
ax.legend()
fig.tight_layout()


################################################################################
## Test 7: noiseless cyclic frequency peaks
################################################################################
# In theory the first peak of the cyclic frequency correlation at tau = Nu
# should give us the frequency of the OFDM symbol. In practice however, the
# authors state that this doesn't give performance. I would like to see what
# the correlation function looks like in a noisy case over a range of cyclic
# frequencies.
#
# Further tests could be done to quantify performance based on how many peaks
# are used to find the OFDM symbol frequency.

# Create frame and extract ground truth values
frame, info = make_frame_fixed(N, K, CP, M, sps)
Nu = info["fft_len"]
Ns = info["symbol_len"]

# Get the second-order correlation
Cy = parameterization.cyclic_autocorrelation_alpha(frame, Nu)

# Plot the results
max_alpha = 10 / Ns
n_alpha = len(Cy)                                   # = len(frame) - Nu
k_peaks = np.round(np.arange(1, 10) * n_alpha / Ns).astype(int)
max_k = math.floor(max_alpha * n_alpha)
fig, ax = plt.subplots(figsize=(9, 7))
# fig.suptitle(f"Test 7: Cyclic Frequency Peaks, noiseless")
ax.plot(np.abs(Cy[:max_k]), label="Cyclic Correlation")
ax.set_xlabel("k-th frequency bin")
ax.set_ylabel("C[Nu, k]")
ax.scatter(k_peaks, np.abs(Cy[k_peaks]), s=150, facecolors="none",
           edgecolors="red", linewidths=2, zorder=3,
           label="OFDM symbol frequency harmonics")
ax.grid(True)
ax.legend()
fig.tight_layout()


################################################################################
## Test 8: noisy cyclic frequency peaks
################################################################################
# Now we consider the noisy case from test 7.
snr_db = 3
frame, info = make_frame_fixed(N, K, CP, M, sps)
frame = channel.AWGN_channel(frame, snr_db)
Nu = info["fft_len"]
Ns = info["symbol_len"]

# Get the second-order correlation
Cy = parameterization.cyclic_autocorrelation_alpha(frame, Nu)

# Plot the results
max_alpha = 10 / Ns
n_alpha = len(Cy)                                   # = len(frame) - Nu
k_peaks = np.round(np.arange(1, 10) * n_alpha / Ns).astype(int)
max_k = math.floor(max_alpha * n_alpha)
fig, ax = plt.subplots(figsize=(9, 7))
fig.suptitle(f"Test 7: Cyclic Frequency Peaks, snr = {snr_db}")
ax.plot(np.abs(Cy[:max_k]), label="Cyclic Correlation")
ax.set_xlabel("k-th frequency bin")
ax.set_ylabel("C[Nu, k]")
ax.scatter(k_peaks, np.abs(Cy[k_peaks]), s=150, facecolors="none",
           edgecolors="red", linewidths=2, zorder=3,
           label="OFDM symbol frequency harmonics")
ax.grid(True)
ax.legend()
fig.tight_layout()

################################################################################
## Test 9: noiseless symbol and cyclic prefix length guess
################################################################################
# Test the accuracy of the symbol and cp guess in noiseless environment

################################################################################
## Test 10: noisy symbol and cyclic prefix length guess
################################################################################
# Test the accuracy of the symbol and cp guess in a noisy environment


plt.show()
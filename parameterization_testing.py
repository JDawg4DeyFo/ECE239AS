# File: parameterization_testing.py
# Author: Jacob Dennon
# Date: December 3rd, 2026
# Description: Testing for parameterization functions.
#
# Focus: the correlation width of the tau = 0 spike of the second order
# cyclostationarity (alpha = 0, i.e. the autocorrelation) of an OFDM frame.
# The useful OFDM symbol duration search must only look at lags beyond it.
#
# Theory (used as ground truth below)
# -----------------------------------
# With random data on the active subcarriers k (signed bin index) and FFT size
# Nf = K * sps, symbol length Ns = Nf + Ncp, the time-averaged autocorrelation
# is, for 0 <= tau < Ns,
#
#	R(tau) = D(tau) * (1 - tau / Ns),	D(tau) = mean_k exp(j 2 pi k tau / Nf)
#
# D is a Dirichlet kernel, periodic in Nf. Its main lobe around tau = 0 is the
# "correlation width": first null at tau ~ Nf / n_active ~ sps. Its copy at
# tau = Nf is the CP peak, of height ~ Ncp / Ns. White noise only adds to
# R(0); every other lag is unbiased.
import OFDM
import parameterization
import numpy as np
import matplotlib.pyplot as plt
import channel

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
w_null = width_first_null(R)
err = np.max(np.abs(R[:info["symbol_len"]] - R_th[:info["symbol_len"]]))

print("Test 1: noiseless")
print(f"  max |R - R_theory| over one symbol: {err:.4f}")
print(f"  true width {w_true}, 10% threshold {w_thr}, first null {w_null}")
assert err < 0.02, "estimated autocorrelation does not match theory"
assert w_null == w_true

fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(9, 7))
fig.suptitle(f"Test 1: |R(tau)|, alpha = 0, sps = {sps}, noiseless")
for ax, lim in ((ax0, max_tau), (ax1, 6 * w_true)):
	ax.plot(np.abs(R[:lim]), label="estimate")
	ax.plot(np.abs(R_th[:lim]), "--", label="theory")
	ax.axvline(w_thr, color="tab:orange", ls=":", label=f"10% threshold: {w_thr}")
	ax.axvline(w_null, color="tab:red", label=f"first null: {w_null}")
	ax.set_xlabel("tau [samples]")
	ax.grid(True)
ax0.axvline(info["fft_len"], color="k", alpha=0.3, label=f"Nf = {info['fft_len']}")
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

plt.show()

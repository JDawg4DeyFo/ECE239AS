# File: modulation_classification.py
# Author: Jacob Dennon
# Date: December 4th, 2026
# Description: This file defines all the proposed methods for blind OFDM symbol
# modulation classification
import numpy as np
import OFDM
################################################################################
## Wang (2010)
################################################################################
def _wang_noise_var_cp(syms, fft_len, cp_len, cp_skip=0):
	"""
	Time-domain noise variance from the CP
	"""
	if cp_len - cp_skip <= 0:
		raise ValueError("No usable CP samples to estimate the noise variance")
	a = syms[:, cp_skip:cp_len]                       # CP samples
	b = syms[:, cp_skip + fft_len:cp_len + fft_len]   # their copies
	n = a.size
	p = (np.sum(np.abs(a) ** 2) + np.sum(np.abs(b) ** 2)) / (2 * n)
	gamma = np.abs(np.sum(a * np.conj(b))) / n
	return max(p - gamma, 0.0)


def wang_channel_est(frame, info, N,
					 *,
					 poly_deg=20,
					 normalize=True,
					 cp_skip=0,
					 sigma_2=None,
					 return_Y=False):
	"""
	Returns |H[k]| for an OFDM frame based on Wang (2010)

	Parameters
	----------
	frame
		Received OFDM frame (time domain, same layout as OFDM.get_OFDM_frame)

	info
		Frame info dict from OFDM.get_OFDM_frame (uses K, fft_len, cp_len,
		symbol_len, idx_data, idx_pilots)

	N
		Number of OFDM symbols to estimate the channel over

	poly_deg
		Degree of the polynomial fit across frequency. None disables smoothing.

	normalize
		Must match the transmitter's `normalize` setting so the frequency-domain
		scaling (and hence sigma^2 and |H|) is consistent with unit-energy symbols

	cp_skip
		Number of leading CP samples to ignore in the noise estimate

	sigma_2
		Known per-subcarrier noise variance. If None it is estimated from the CP.

	Returns
	-------
	H
		Smoothed channel magnitude |H~[k]| on the K logical subcarriers
		(standard FFT order, 0 on null subcarriers)

	sigma_2
		Per-subcarrier (frequency-domain) noise variance, needed for Eq. (24)
		and Eq. (34)

	Y
		(only if return_Y) N x K received frequency-domain symbols Y[m, k]
	"""
	K = info["K"]
	fft_len = info["fft_len"]
	cp_len = info["cp_len"]
	sym_len = info["symbol_len"]
	idx_active = np.sort(np.concatenate((info["idx_data"], info["idx_pilots"])))
	n_active = len(idx_active)

	n_avail = len(frame) // sym_len
	if N > n_avail:
		raise ValueError(f"Frame only holds {n_avail} OFDM symbols, asked for {N}")

	# Split into symbols: syms[m, :] is the m-th OFDM symbol incl. CP
	syms = np.asarray(frame[:N * sym_len]).reshape(N, sym_len)

	# Remove CP and FFT. Undo the transmitter scaling so that, with no channel
	# and no noise, Y[m, k] equals the transmitted constellation point.
	#   tx: x = ifft(X) * sqrt(F) [* sqrt(F / n_active)]
	scale = 1 / np.sqrt(fft_len)
	if normalize:
		scale = scale * np.sqrt(n_active / fft_len)
	Y_full = np.fft.fft(syms[:, cp_len:], axis=1) * scale

	# Keep the K logical subcarriers (undo the sps zero-padding). Y[m, k]
	Y = np.concatenate((Y_full[:, :K // 2], Y_full[:, fft_len - K // 2:]), axis=1)

	# Noise variance in the same (frequency-domain) units as Y
	if sigma_2 is None:
		sigma_t2 = _wang_noise_var_cp(syms, fft_len, cp_len, cp_skip)
		sigma_2 = sigma_t2 * scale ** 2 * fft_len   # unitary FFT keeps sigma_t2

	# Eq. (26): |H_k| = sqrt( (1/N) sum_n |Y_k(n)|^2 - sigma^2 )
	pwr = np.mean(np.abs(Y[:, idx_active]) ** 2, axis=0)
	H_raw = np.sqrt(np.maximum(pwr - sigma_2, 0.0))

	# Polynomial smoothing across frequency. Fit in increasing-frequency order
	# (k - K for the upper half of the FFT bins), otherwise the band edges
	# would sit next to each other and the fit would see a fake discontinuity.
	if poly_deg is not None and n_active > poly_deg:
		f = np.where(idx_active < K // 2, idx_active, idx_active - K)
		p = np.polynomial.Polynomial.fit(f, H_raw, poly_deg)   # well-conditioned
		H_act = p(f)
	else:
		H_act = H_raw
	H_act = np.maximum(H_act, 1e-6)   # |H| must stay positive (we divide by it)

	H = np.zeros(K)
	H[idx_active] = H_act

	if return_Y:
		return H, sigma_2, Y
	return H, sigma_2

def _ks_2samp_stat(z, ref_sorted):
	"""Two-sample K-S statistic, Eq. (10). ref_sorted must be sorted."""
	z = np.sort(z)
	pts = np.concatenate((z, ref_sorted))
	F1 = np.searchsorted(z, pts, side="right") / len(z)
	F0 = np.searchsorted(ref_sorted, pts, side="right") / len(ref_sorted)
	return np.max(np.abs(F1 - F0))


def _phase_diff(y):
	"""Eq. (27) along axis 0 (time), wrapped to [0, 2*pi)."""
	return np.mod(np.angle(y[:-1]) - np.angle(y[1:]), 2 * np.pi)


def wang_MC(frame, info, N,
			*,
			qam_orders=(4, 16, 64),
			psk_orders=(4, 8, 16),
			n_ref=10000,
			rng=None,
			**est_kwargs):
	"""
	Classify the modulation of an OFDM frame from Wang (2010). Assumes every 
	data subcarrier of every OFDM symbol uses the same modulation. Here,
	two-sample tests are used.

	Parameters
	----------
	frame
		Received OFDM frame (starts on a symbol boundary)

	info
		Frame info dict from OFDM.get_OFDM_frame

	N
		Number of OFDM symbols to use (channel assumed static over them)

	qam_orders, psk_orders
		Candidate orders. Must include 4 in qam_orders.

	n_ref
		Number of simulated samples per reference ECDF

	rng
		numpy Generator, integer seed, or None (for the reference samples)

	**est_kwargs
		Passed to wang_channel_est (poly_deg, normalize, cp_skip, sigma_2)

	Returns
	-------
	M
		Modulation order

	kind
		'qam' or 'psk'
	"""
	import OFDM
	rng = OFDM._get_rng(rng)
	if 4 not in qam_orders:
		raise ValueError("qam_orders must include 4 (the constant-envelope case)")

	H, sigma_2, Y = wang_channel_est(frame, info, N, return_Y=True, **est_kwargs)

	# Data subcarriers only (pilots are known BPSK)
	idx = np.asarray(info["idx_data"])
	y = Y[:, idx] / H[idx]                    # Eq. (33), shape (N, n_data)
	noise_l = sigma_2 / H[idx] ** 2           # per-subcarrier noise after EQ

	def ref_noise(shape):
		var = noise_l[rng.integers(0, len(idx), size=shape[-1])]
		return np.sqrt(var / 2) * (rng.standard_normal(shape)
								   + 1j * rng.standard_normal(shape))

	# Stage 1: magnitude test among QAM orders (Sec. III-B1)
	z = np.abs(y).ravel()
	D = {}
	for M in qam_orders:
		pts = OFDM._constellation_array(M, "qam")
		ref = np.abs(rng.choice(pts, n_ref) + ref_noise((n_ref,)))
		D[M] = _ks_2samp_stat(z, np.sort(ref))
	M_hat = min(D, key=D.get)

	# Stage 2: phase-difference test among PSK orders (Sec. III-B2).
	# Reference pairs share a subcarrier (same noise variance), like the data.
	if M_hat == 4 and len(psk_orders) > 0 and N > 1:
		z = _phase_diff(y).ravel()
		D = {}
		for M in psk_orders:
			pts = OFDM._constellation_array(M, "psk")
			ref = rng.choice(pts, (2, n_ref)) + ref_noise((2, n_ref))
			D[M] = _ks_2samp_stat(z, np.sort(_phase_diff(ref).ravel()))
		M_hat = min(D, key=D.get)
		return M_hat, ("qam" if M_hat == 4 else "psk")

	return M_hat, "qam"

################################################################################
## Gupta (2020)
################################################################################
# Classes this implementation can tell apart MSK and OQSK
GUPTA_CLASSES = (("qam", 2), ("qam", 4), ("qam", 16))   # BPSK, QPSK, 16-QAM


def _gupta_c42(X, noise):
	"""
	Normalized fourth-order cumulant with two conjugations
	"""
	p = np.mean(np.abs(X) ** 2, axis=1)
	c = (np.mean(np.abs(X) ** 4, axis=1) - 2 * p ** 2
		 - np.abs(np.mean(X ** 2, axis=1)) ** 2)
	return np.mean(c / np.maximum(p - noise, 1e-12) ** 2)


def gupta_features(frame, symbol_len, *, sigma_2=0.0, n_sym=None, rng=None):
	"""
	Stage-1 and stage-2 features. No syncrhonization required.

	Parameters
	----------
	frame
		Received samples (any timing, frequency or phase offset)

	symbol_len
		OFDM symbol length incl. CP (K in the paper; info["symbol_len"])

	sigma_2
		Time-domain noise variance C21,W. The paper measures it from the
		receiver noise floor. 0 ignores noise (high-SNR approximation).

	n_sym
		Number of OFDM symbols M to average over. Default: all whole blocks.

	rng
		numpy Generator, integer seed, or None (for theta_u)

	Returns
	-------
	C42R, C42U
		Stage-1 feature (DFT of r) and stage-2 feature (DFT of r^2)
	"""
	rng = OFDM._get_rng(rng)
	K = symbol_len
	n_avail = len(frame) // K
	n_sym = n_avail if n_sym is None else n_sym
	if n_sym < 1 or n_sym > n_avail:
		raise ValueError(f"Frame holds {n_avail} blocks of {K}, asked for {n_sym}")

	r = np.asarray(frame[:n_sym * K]).reshape(n_sym, K)

	# Random circular shift
	theta = rng.integers(-K // 2, K // 2, size=(n_sym, 1))
	ramp = np.exp(-2j * np.pi * np.arange(K)[None, :] * theta / K)

	R = np.fft.fft(r, axis=1) / np.sqrt(K) * ramp        # Eq. (5)
	U = np.fft.fft(r ** 2, axis=1) / np.sqrt(K) * ramp   # Eq. (12)

	# Noise power
	Ps = np.maximum(np.mean(np.abs(r) ** 2, axis=1) - sigma_2, 0.0)
	noise_U = 4 * Ps * sigma_2 + 2 * sigma_2 ** 2

	return _gupta_c42(R, sigma_2), _gupta_c42(U, noise_U)


def gupta_calibrate(K, CP, n_sym, *,
					snr_db=20.0,
					channel=None,
					n_trials=200,
					rng=None,
					**frame_kwargs):
	"""
	Thresholds for gupta_MC, from simulated features 

	Parameters
	----------
	K, CP, n_sym
		Subcarriers, CP ratio and OFDM symbols per frame (as OFDM.get_OFDM_frame)

	snr_db
		SNR for the calibration frames (noise variance 10^(-snr/10) with the
		default unit-power frames)

	channel
		Optional callable y = channel(x, rng) applied before the noise
		(multipath, timing/frequency/phase offsets, ...). Calibrate under the
		same conditions you test under.

	n_trials
		Frames per class

	rng
		numpy Generator, integer seed, or None

	**frame_kwargs
		Passed to OFDM.get_OFDM_frame (sps, pilot_spacing, num_nulls_*, ...)

	Returns
	-------
	thresholds
		dict with
		eta_2 : stage 1, C42R >= eta_2 (or <, see 'qam16_above') -> 16-QAM
		eta_4 : stage 2, BPSK / QPSK boundary on C42U
		qam16_above, bpsk_above : which side of each threshold is which class
		means : the class means {(kind, M): (mean C42R, mean C42U)}
	"""
	rng = OFDM._get_rng(rng)
	sigma_2 = 10 ** (-snr_db / 10)

	means = {}
	for kind, M in GUPTA_CLASSES:
		f = []
		for _ in range(n_trials):
			x, info = OFDM.get_OFDM_frame(n_sym, K, CP, M, kind=kind, rng=rng,
										  return_info=True, **frame_kwargs)
			y = channel(x, rng) if channel is not None else x
			y = y + np.sqrt(sigma_2 / 2) * (rng.standard_normal(len(y))
											+ 1j * rng.standard_normal(len(y)))
			f.append(gupta_features(y, info["symbol_len"], sigma_2=sigma_2,
									n_sym=n_sym, rng=rng))
		means[(kind, M)] = tuple(np.mean(f, axis=0))

	bpsk, qpsk, qam16 = (means[c] for c in GUPTA_CLASSES)
	psk_r = (bpsk[0] + qpsk[0]) / 2            # BPSK/QPSK share stage 1 (mu_2 ~ mu_3)
	return {
		"eta_2": (psk_r + qam16[0]) / 2,
		"qam16_above": qam16[0] > psk_r,
		"eta_4": (bpsk[1] + qpsk[1]) / 2,
		"bpsk_above": bpsk[1] > qpsk[1],
		"means": means,
	}


def gupta_MC(frame, info, thresholds, *, sigma_2=0.0, n_sym=None, rng=None):
	"""
	Blind two-stage modulation classifier from Gupta. Stage 1 --> MSK, OQPSK,
	16-QAM. Stage 2 --> BPSK, QPSK

	Parameters
	----------
	frame
		Received samples (timing, frequency and phase offsets allowed)

	info
		Frame info dict (uses info["symbol_len"])

	thresholds
		Output of gupta_calibrate

	sigma_2
		Time-domain noise variance (0 ignores noise)

	n_sym, rng
		See gupta_features

	Returns
	-------
	M
		Modulation order (2 = BPSK, 4 = QPSK, 16 = 16-QAM)

	kind
		'qam' (OFDM.py labels BPSK and QPSK as kind='qam')
	"""
	c42r, c42u = gupta_features(frame, info["symbol_len"], sigma_2=sigma_2,
								n_sym=n_sym, rng=rng)

	# Stage 1, Eq. (23)
	if (c42r >= thresholds["eta_2"]) == thresholds["qam16_above"]:
		return 16, "qam"

	# Stage 2, Eq. (24)
	if (c42u >= thresholds["eta_4"]) == thresholds["bpsk_above"]:
		return 2, "qam"
	return 4, "qam"

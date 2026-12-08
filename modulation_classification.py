# File: parameterization.py
# Author: Jacob Dennon
# Date: December 4th, 2026
# Description: This file defines all the proposed methods for blind OFDM symbol
# modulation classification
import numpy as np

################################################################################
## Chaudhari (2022)
################################################################################
def chaudhari_MC(frame):
	"""
	Takes an OFDM frame and returns the modulation scheme used.

	Parameters
	----------
	frame
		OFDM Frame

	Returns
	-------
	M
		Modulation order

	type
		Type of moudlation: QAM, PSK
	"""
	M = 4
	kind = 'qam'
	return M, kind

################################################################################
## Wang (2010)
################################################################################
def _wang_noise_var_cp(syms, fft_len, cp_len, cp_skip=0):
	"""
	Time-domain noise variance from the CP. The CP sample r[n] and its copy
	r[n + fft_len] carry the same signal (up to a CFO phase rotation) plus
	independent noise, so

		E|r[n]|^2 + E|r[n+N]|^2 - 2|E r[n] r*[n+N]|  =  2 sigma_t^2

	Using |correlation| instead of |r[n] - r[n+N]|^2 makes this robust to an
	unknown frequency offset. cp_skip drops the first CP samples, which are
	corrupted by ISI from the previous symbol when the channel has memory.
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
					 poly_deg=6,
					 normalize=True,
					 cp_skip=0,
					 sigma_2=None):
	"""
	Returns |H[k]| for an OFDM frame (Wang & Wang 2010, Sec. III-D, Eq. 26).
	Assumes the constellation has unit energy and the channel is static over
	the N OFDM symbols. The frame must start on an OFDM symbol boundary.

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
		Number of leading CP samples to ignore in the noise estimate (set this
		to roughly the channel length for multipath channels)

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
		H_act = np.maximum(p(f), 1e-6)   # |H| must stay positive (we divide by it)
	else:
		H_act = H_raw

	H = np.zeros(K)
	H[idx_active] = H_act

	return H, sigma_2

def wang_MC(frame, info, N):
	"""
	Returns the order and kind (PSK or QAM) of modulation for an OFDM frame.

	Parameters
	----------
	frame
		OFDM frame

	info
		Dictionary of information about OFDM frame

	N
		Number of OFDM symbols to estimate the channel over.

	Returns
	-------
	M
		Array of modulation orders for each OFDM symbol

	kind
		Array of modulation kinds for each OFDM symbol
	
	"""
	# break into symbols from est
	# run MC and ch est for each symbol
	H_hat, sigma_2 = wang_channel_est(frame, info, N)
	# return list of order and kind for 


	M = 16
	kind = 'qam'

	return M, kind
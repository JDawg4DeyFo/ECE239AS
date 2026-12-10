# File: parameterization.py
# Author: Jacob Dennon
# Date: December 1st, 2026
# Description: This file defines all the proposed methods for blind OFDM symbol
# parameterization.
import numpy as np

################################################################################
## Helper functions
################################################################################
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

def cyclic_autocorrelation_alpha(x, tau):
	"""
	Second order cyclic autocorrelation for a given tau. Array values vary by
	alpha

		C[alpha] = 1/(L - tau) * sum_n x[n + tau] x*[n] e^{-j 2 pi alpha n}

	Parameters
	----------
	x
		Input signal, length L

	tau
		Lag to compute second order cyclic auotcorrelation at

	Returns
	-------
	C
		Complex array C[k] of len(alpha) for a given tau.
		alpha = k / len(x - tau)
	"""
	x = np.asarray(x, dtype=complex)
	# compute FFT of lag
	p = x[tau:] * np.conj(x[:len(x)-tau])
	C = np.fft.fft(p) / len(p)
	return C

def cyclic_autocorrelation(x, max_tau, alpha=0):
	"""
	Second order cyclic autocorrelation for every lag 0 <= tau < max_tau at
	once, computed with FFTs.

		C[tau] = 1/(L - tau) * sum_n x[n + tau] x*[n] e^{-j 2 pi alpha n}

	Parameters
	----------
	x
		Input signal, length L

	max_tau
		Number of lags to return

	alpha
		Cyclic frequency in cycles/sample. alpha = 0 is the ordinary
		autocorrelation

	Returns
	-------
	C
		Complex array of length max_tau. Use np.abs(C): an OFDM spectrum that
		is not symmetric about DC gives C a nonzero imaginary part.
	"""
	x = np.asarray(x, dtype=complex)
	L = len(x)
	if not 0 < max_tau <= L:
		raise ValueError("max_tau must be in (0, len(x)]")

	z = x * np.exp(1j * 2 * np.pi * alpha * np.arange(L)) if alpha else x

	# Zero pad to >= L + max_tau so the circular correlation is linear
	nfft = 1 << int(np.ceil(np.log2(L + max_tau)))
	r = np.fft.ifft(np.fft.fft(x, nfft) * np.conj(np.fft.fft(z, nfft)))[:max_tau]

	# Unbiased: lag tau only has L - tau products
	return r / (L - np.arange(max_tau))

def estimate_bandwidth(x, nseg=256):
	"""
	Occupied bandwidth measured against the noise floor.

	Parameters
	----------
	x
		Input signal

	nseg
		Segment (FFT) length. Shortened to len(x) // 8 for short inputs

	Returns
	-------
	BW_hat
		Band edge as a fraction of the positive half band: 1 / sps for an
		oversampled OFDM signal, ~1 when sps = 1
	"""
	x = np.asarray(x, dtype=complex)
	nseg = max(16, min(nseg, len(x) // 8))
	n_avg = len(x) // nseg
	segs = x[:n_avg * nseg].reshape(n_avg, nseg) * np.hanning(nseg)
	psd = np.mean(np.abs(np.fft.fft(segs, axis=1)) ** 2, axis=0)

	lo, hi = np.percentile(psd, [10, 90])
	lo = max(lo, hi * 1e-2)
	thr = min(4 * lo, np.sqrt(lo * hi))

	pos = psd[:nseg // 2]		# positive frequencies, as before
	above = np.flatnonzero(pos > thr)
	if len(above) == 0:		# no band edge found (very low SNR): assume full band
		return 1.0
	return (above[-1] + 1) / len(pos)
################################################################################
## Chaudhari (2022)
################################################################################
def chaudhari_sample_guess(frame):
	"""
	Returns a guess for useful samples in an OFDM symbol. Calculated through
	second-order cyclostationarity.

	Parameters
	----------
	frame
		A complex BB OFDM frame

	sps
		oversampling factor

	Returns
	-------
	Nu_hat
		Estimated number of useful samples in an OFDM symbol
	"""
	# Find the sample guess from the ordinary auto correlation (alpha = 0)
	# Nu_hat = arg tau max Cy[0, tau]
	max_tau = len(frame) // 2 # worst case is a two symbol frame
	Cy = cyclic_autocorrelation(frame, max_tau, alpha = 0)
	
	# We need a min_tau to prevent the decay of R(0) from triggering a false
	# postiive. there is a sinc like decay. From parameterization_testing.py, we
	# can guess that about after the fourth correlation null is good... need to
	# look at closer
	min_tau = nth_null(Cy, 4)
	
	# Make our guess
	Nu_hat = np.argmax(np.abs(Cy[min_tau:])) + min_tau

	return Nu_hat

def chuadhari_symbol_and_cp_guess(frame, Nu, num_peaks = 3):
	"""
	Returns a guess for the complex BB TD OFDM symbol length and CP length

	Parameters
	----------
	frame
		OFDM frame

	Nu
		Guess for useful symbol length. Calculated from chuadhari_sample_gues().

	num_peaks
		Number of peaks to average result over

	Returns
	-------
	Ns_hat
		OFDM symbol legnth guess

	Ncp_hat
		Cyclic prefix length guess
	"""
	# This helper function finds the i-th harmonic of the symbol period
	def i_th_symbol_period(Cy, Tu, i):
		# Chaudhari assumes alpha must be between Tu and 1.5 Tu (CP < 1/2)
		alpha_min = i / (1.5 * Tu)
		alpha_max = i / Tu

		# Convert alpha values to kdx values for Cy bins
		K = len(Cy)
		k_min = np.round(alpha_min * K).astype(int)
		k_max = np.round(alpha_max * K).astype(int)

		# Find best peak (k_max inclusive, so the CP -> 0 edge is searched too)
		k_guess = np.argmax(np.abs(Cy[k_min:k_max + 1])) + k_min
		# The i-th harmonic sits at alpha_i = i / Ts, so Ts = i / alpha_i
		alpha_guess = k_guess / K
		Tsi_hat = i / alpha_guess

		return Tsi_hat

	# Cyclic autocorrelation over alpha at tau = Nu: the CP makes peaks at
	# alpha = i / Ts
	Cy = cyclic_autocorrelation_alpha(frame, int(Nu))

	# Make period guess over number of peaks
	# for num peaks = 3, we want [1, 2, 3] not [0, 1, 2]
	i = np.arange(1, num_peaks + 1)
	Tsi_hat = np.zeros(num_peaks)
	Tu = Nu # assuming Fs = 1
	for idx in i:
		Tsi_hat[idx - 1] = i_th_symbol_period(Cy, Tu, idx)

	# Each harmonic gives its own estimate of Ts: average them
	Ts_hat = np.mean(Tsi_hat)
	Ns_hat = int(np.round(Ts_hat)) # assuming Fs = 1, Ns is a whole number of samples
	Ncp_hat = Ns_hat - Nu

	return Ns_hat, Ncp_hat

	

def chaudhari_parameterization(frame):
	"""
	Blindly returns parameters of an OFDM frame.

	Parameters
	----------
	frame
		Blind OFDM frame

	Returns
	-------
	Nu_hat
		useful symbol duration
	"""

	# Flow of parameterization
	# 1: useful symbol length
	# 2: symbol length
	# 3: cyclic prefix
	# 4: number of subcarriers
	# 5: oversampling factor
	# 6: sync and MC

	# 1.) useful symbol length
	Nu_hat = chaudhari_sample_guess(frame)
	Tu_hat = Nu_hat # Fs = 1

	# 2.) symbol length and 3.) cyclic prefix
	Ns_hat, Ncp_hat = chuadhari_symbol_and_cp_guess(frame, Nu_hat, num_peaks=3)

	# 4.) Number of sub carriers
	# first we need estimate of BW, measured against the noise floor (a 99%
	# power threshold lands in the noise floor when sps > 1)
	BW_hat = estimate_bandwidth(frame)

	# estimate number of subcarriers, K_hat
	K_hat = 2**(np.round(np.log2(BW_hat * Tu_hat)).astype(int))

	# 5.) Oversampling factor (sps) estimation
	rho_hat =  np.round(Nu_hat / K_hat).astype(int)


	# 5.5) Chaudhari uses rho_hat to get a finer estimation of N_u and N_cp
	Nu_hathat = rho_hat * K_hat
	Ncp_hathat = Ns_hat - Nu_hathat

	params = {"Nu": Nu_hathat,
	          "Ns": Ns_hat,
			  "Ncp": Ncp_hathat,
			  "K": K_hat,
			  "sps": rho_hat}
	return params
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
################################################################################
## Chaudhari (2022)
################################################################################
def chaudhari_sample_guess(frame, sps):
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
	max_tau = len(frame) / 2 # worst case is a two symbol frame
	Cy = cyclic_autocorrelation(frame, max_tau, alpha = 0)
	
	# We need a min_tau to prevent the decay of R(0) from triggering a false
	# postiive. there is a sinc like decay. From parameterization_testing.py, we
	# can guess that about after the fourth correlation null is good... need to
	# look at closer
	min_tau = nth_null(Cy, 4)
	
	# Make our guess
	Nu_hat = np.argmax(Cy[min_tau:])

	return Nu_hat

def chaudhari_parameterization():

	# Flow of parameterization
	# useful symbol length
	# symbol length
	# cyclic prefix
	# # of subcarrier
	# oversampling factor
	# sync and MC


	params = 0
	return params
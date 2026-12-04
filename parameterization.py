# File: parameterization.py
# Author: Jacob Dennon
# Date: December 1st, 2026
# Description: This file defines all the proposed methods for blind OFDM symbol
# parameterization.
import numpy as np

################################################################################
## Chaudhari (2022)
################################################################################
def second_order_cyclostationarity(y, v, alpha):
	"""
	Returns the second order cyclostationarity of a given signal.

	Parameters
	----------
	y
		Input signal

	v
		Delayed input signal. v[n] = y[n + tau]

	alpha
		Cyclic frequency. For this appplication alpha = 0

	Returns
	-------
	C_y
		Second order cyclostationarity
	"""
	N = len(y)
	n = np.arange(N)
	C_y = (1 / N) * np.sum(v * np.conj(y) * np.exp(-1j * 2 * np.pi * alpha * n))

	return C_y

def cyclic_autocorrelation(x, max_tau, alpha=0):
	"""
	Second order cyclic autocorrelation for every lag 0 <= tau < max_tau at
	once, computed with FFTs. Same quantity as second_order_cyclostationarity,
	but O(L log L) for the whole sweep instead of O(L) per lag.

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
	# We need to define a lower bound for tau. Otherwise, tau = 0 will be
	# returned every time. For now, we will assume tau_min = 5 * sps
	tau_min = 5 * sps
	tau_range = 10

	# Create an array of Cy according to tau
	Cy_tau = np.zeros()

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
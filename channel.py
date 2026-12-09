# File: channel.py
# Author: Jacob Dennon
# Date: November 14th, 2026
# Description: This file will define channel functions. Given a complex BB input
# signal, these functions will output the complex BB RX signal.
import numpy as np
################################################################################
def AWGN_channel(x, snr_db):
	"""
	Add White Gaussian Noise to the input signal

	Parameters
	----------
	x
		The input signal

	snr_db
		Target SNR in dB
	
	Returns
	-------
	y
		Noisy signal
	"""

	# Generate the noise
	rng = np.random.default_rng()

	p = np.mean(np.abs(x) ** 2)
	var = p / 10 ** (snr_db/10)
	noise = np.sqrt(var/2) * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))

	y = x + noise
	return y

def multipath_channel(x, taps=4, maxdelay=8, rng=None, return_taps=False):
	"""
	Add a wideband multipath component to the input signal. First signal is LOS.
	Paths decay exponentially.

	Parameters
	----------
	x
		Input signal

	taps
		Number of paths

	maxdelay
		Maximum delay a path can have, in samples. Keep it below the CP length

	rng
		numpy Generator or seed, for repeatable channels

	return_taps
		Whether or not to return the impulse response h. Default = False

	Returns
	-------
	y
		Multipath signal, same length as x

	h
		Channel impulse response (h[d_p] = h_p)
	"""
	rng = np.random.default_rng(rng)

	# Delays: first path at 0, the rest distinct in 1..maxdelay
	delays = np.sort(np.append(0, rng.choice(np.arange(1, maxdelay + 1), taps - 1, replace=False)))

	# Exponentially decaying average power, normalized to 1
	power = np.exp(-delays / (maxdelay / 3))
	power = power / np.sum(power)

	# Complex Gaussian gains
	gains = np.sqrt(power / 2) * (rng.standard_normal(taps) + 1j * rng.standard_normal(taps))

	h = np.zeros(delays[-1] + 1, dtype=complex)
	h[delays] = gains
	y = np.convolve(x, h)[:len(x)]

	if return_taps:
		return y, h
	return y

def full_channel(x, Nu, taps=4, maxdelay=8, phase_offset=0, eps=0, snr_db=None,
	return_taps=False):
	"""
	Multipath, phase offset, CFO, then optional AWGN

	Parameters
	----------
	x
		Input signal

	Nu
		Useful symbol length (FFT length) in samples, used to scale eps

	taps, maxdelay
		Passed to multipath_channel

	phase_offset
		Phase offset between RX and TX, in radians

	eps
		CFO in units of the subcarrier spacing (same units chaudhari_cfo
		returns). Includes doppler

	snr_db
		SNR in dB. Default None: no noise

	return_taps
		Whether or not to return the channel impulse response h

	Returns
	-------
	y
		RX Signal

	h
		Channel impulse response
	"""
	y, h = multipath_channel(x, taps, maxdelay, return_taps=True)
	n = np.arange(len(y))
	y = np.exp(1j * phase_offset) * np.exp(2j * np.pi * eps * n / Nu) * y
	if snr_db is not None:
		y = AWGN_channel(y, snr_db)

	if return_taps:
		return y, h
	return y



#################
#TO DO:

# Add default value for var in AWGN channel
# Figure out how to incorporate sampling frequency and carrier frequency correctly
# think about distribution of mutlipath gain
#	assume each h_p has same gain and uniform varying phase?
#	assume narrowband?
#	assume h_p follows a more nuanced model?
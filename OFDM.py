# File: OFDM.py
# Author: Jacob Dennon
# Date: November 12th, 2026
# Description: This file will define all the helper functions required for the
# project simulations.
import numpy as np
import math
import random

################################################################################
def _get_rng(rng=None):
	"""Accept a Generator, a seed, or None and return a Generator."""
	if isinstance(rng, np.random.Generator):
		return rng
	return np.random.default_rng(rng)


################################################################################
def _constellation_array(M, kind="qam"):
	"""Unit-average-power constellation as an array indexed by symbol label."""
	kind = kind.lower()

	if kind == "psk":
		if M < 2:
			raise ValueError("PSK needs M >= 2")
		# M=2 gives BPSK (+1, -1); M=4 gives a rotated QPSK; M=8 gives 8-PSK
		return np.exp(2j * np.pi * np.arange(M) / M)

	if kind == "qam":
		if M == 2:                       # BPSK
			return np.array([-1.0, 1.0], dtype=complex)
		M_sqrt = math.isqrt(M)
		if M_sqrt * M_sqrt != M or (M_sqrt & (M_sqrt - 1)) != 0:
			raise ValueError(
				f"Square QAM needs M = 4, 16, 64, 256, ... (got {M}). "
				"Use kind='psk' for 8-PSK etc.")
		A = math.sqrt(3 / (2 * (M - 1)))          # gives unit avg power
		levels = A * (2 * np.arange(M_sqrt) + 1 - M_sqrt)
		# idx = j + i*M_sqrt  ->  real part from i, imag part from j
		# (same labeling as the original version; not Gray coded)
		return (levels[:, None] + 1j * levels[None, :]).reshape(-1)

	raise ValueError("kind must be 'qam' or 'psk'")

################################################################################

def get_constellation(M, kind="qam"):
	"""
	Return the constellation as a dict {label: complex point}.

	Parameters
	----------
	M
		Modulation order. kind='qam': 2 (BPSK), 4, 16, 64, 256, ...
		kind='psk': any M >= 2 (2, 4, 8, ...)

	kind
		'qam' or 'psk'
	"""
	pts = _constellation_array(M, kind)
	return {i: complex(p) for i, p in enumerate(pts)}

def gen_rand_qam_symbols(N, M, *, kind="qam", rng=None, return_indices=False):
	"""
	Return N random M-ary symbols (unit average power).

	Parameters
	----------
	N
		The number of symbols to return

	M
		The modulation order

	kind
		'qam' (default; also gives BPSK for M=2) or 'psk'

	rng
		numpy Generator, integer seed, or None

	return_indices
		Also return the integer labels of the drawn symbols. Default False

	Returns
	-------
	symbols
		A set of N random symbols

	constellation
		The constellation from which symbols are drawn {label: point}

	indices
		(only if return_indices) labels of the drawn symbols
	"""
	rng = _get_rng(rng)
	pts = _constellation_array(M, kind)
	idx = rng.integers(0, M, size=N)
	symbols = pts[idx]
	constellation = {i: complex(p) for i, p in enumerate(pts)}

	if return_indices:
		return symbols, constellation, idx
	return symbols, constellation

################################################################################
# OFDM Subcarriers
# Return lists of indices
# Indices are in fft shifted form
def get_subcarrier_indices(
		num_subcarriers,
		pilot_spacing,
		num_nulls_dc=1,
		num_nulls_lower=1,
		num_nulls_upper=1,
		*,
		pilot_offset=0):
	"""
	Returns lists of OFDM indices

	Parameters
	----------
	num_subcarriers
		Number of subcarriers K (must be even)

	pilot_spacing
		A pilot is placed on every pilot_spacing-th *occupied* subcarrier,
		counting in increasing frequency. None or 0 disables pilots.

	num_nulls_dc
		Number of nulls around DC

	num_nulls_lower
		Number of nulls at the lowest frequencies

	num_nulls_upper
		Number of nulls at the highest frequencies

	pilot_offset
		Index of the first pilot. Default 0

	Returns
	-------
	idx_subs_data
		indices of data sub carriers

	idx_subs_pilots
		indices of pilot sub carriers

	idx_subs_nulls
		indices of null sub carriers
	"""
	K = num_subcarriers
	if K % 2 != 0:
		raise ValueError("num_subcarriers must be even")

	nulls = set()

	# DC nulls
	for i in range(num_nulls_dc):
		o = 0 if i == 0 else ((i + 1) // 2) * (1 if i % 2 == 1 else -1)
		nulls.add(o % K)

	# Band-edge guards
	for i in range(num_nulls_lower):
		nulls.add(K // 2 + i)
	for i in range(num_nulls_upper):
		nulls.add(K // 2 - 1 - i)

	if len(nulls) >= K:
		raise ValueError("Too many null subcarriers")

	# Occupied bins listed in increasing frequency
	freq_order = np.fft.fftshift(np.arange(K))
	occupied = [int(b) for b in freq_order if b not in nulls]

	if pilot_spacing:
		pilots = occupied[pilot_offset::pilot_spacing]
	else:
		pilots = []
	pilot_set = set(pilots)
	data = [b for b in occupied if b not in pilot_set]

	return (np.sort(np.asarray(data, dtype=int)),
			np.sort(np.asarray(pilots, dtype=int)),
			np.sort(np.asarray(sorted(nulls), dtype=int)))
################################################################################
def get_OFDM_frame(N, K, CP, M,
	*,
	sps = 1,
	pilot_spacing = 4,
	num_nulls_dc=1,
	num_nulls_lower=1,
	num_nulls_upper=1,):
	"""
	This function will return the complex baseband time domain of one general
	OFDM frame

	Parameters
	----------
	N
		Number of symbols
		
	K
		Number of sub carriers
	
	pilot_spacing
		Number of sub carriers in between pilots

	sps
		Samples per symbol
	
	CP
		Ratio of cyclic prefix length to ofdm symbol length

	num_nulls_dc
		Number of DC nulls

	num_nulls_lower
		Number of lower band nulls

	num_nulls_upper
		Number of upper band nulls
	"""
	symbols = []

	for i in range(N):
		symbols.append(get_OFDM_symbol(K, CP, M, 
			sps=sps, 
			pilot_spacing=pilot_spacing, 
			num_nulls_dc=num_nulls_dc,
			num_nulls_lower=num_nulls_lower,
			num_nulls_upper=num_nulls_upper))

	return np.concatenate(symbols)
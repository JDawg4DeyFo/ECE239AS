# File: OFDM.py
# Author: Jacob Dennon
# Date: November 12th, 2026
# Description: This file will define all the OFDM helper functions required for 
# the project simulations.
# Revised by Claude Dec 1st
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
def get_OFDM_symbol(K, CP, M,
					*,
					pilot_spacing=4,
					sps=1,
					num_nulls_dc=1,
					num_nulls_lower=1,
					num_nulls_upper=1,
					kind="qam",
					pilot_mode="fixed",
					pilot_seed=0,
					normalize=True,
					rng=None,
					return_sequence=False):
	"""
	Return the complex baseband time-domain samples of one OFDM symbol

	Parameters
	----------
	K
		Number of sub carriers

	CP
		Ratio of cyclic prefix length to OFDM symbol

	M
		Modulation order of the data subcarriers

	pilot_spacing
		A pilot on every pilot_spacing-th occupied subcarrier

	sps
		Samples per symbol

	num_nulls_dc, num_nulls_lower, num_nulls_upper
		Number of DC / lower-edge / upper-edge null subcarriers

	kind
		'qam' or 'psk' for the data subcarriers

	pilot_mode
		'fixed'  : known BPSK pilots, identical in every OFDM symbol
				   (generated from pilot_seed)
		'random' : fresh random M-ary symbols each time

	pilot_seed
		Seed for the fixed pilot sequence

	normalize
		If True the time-domain signal has unit average power, otherwise IFFT is
		unitary

	rng
		numpy Generator, integer seed, or None

	return_sequence
		Whether or not to return the length-K frequency-domain symbol vector

	Returns
	-------
	x_n
		Time-domain samples, length K*sps + CP length

	sequence
		(only if return_sequence) Frequency-domain symbols on the K logical
		subcarriers, standard FFT order, zeros on nulls
	"""
	rng = _get_rng(rng)

	idx_data, idx_pilots, idx_nulls = get_subcarrier_indices(
		K, pilot_spacing,
		num_nulls_dc=num_nulls_dc,
		num_nulls_lower=num_nulls_lower,
		num_nulls_upper=num_nulls_upper)

	# Data and pilot values
	data, _ = gen_rand_qam_symbols(len(idx_data), M, kind=kind, rng=rng)

	if pilot_mode == "fixed":
		prng = np.random.default_rng(pilot_seed)
		pilots = prng.choice([-1.0, 1.0], size=len(idx_pilots)).astype(complex)
	elif pilot_mode == "random":
		pilots, _ = gen_rand_qam_symbols(len(idx_pilots), M, kind=kind, rng=rng)
	else:
		raise ValueError("pilot_mode must be 'fixed' or 'random'")

	sequence = np.zeros(K, dtype=complex)
	sequence[idx_data] = data
	sequence[idx_pilots] = pilots

	# Oversample by zero-padding the middle of the spectrum
	N = K * sps
	X = np.zeros(N, dtype=complex)
	X[:K // 2] = sequence[:K // 2]          # DC and positive freqs
	X[N - K // 2:] = sequence[K // 2:]      # negative freqs

	# Unitary IFFT, optionally rescaled to unit average power
	n_active = len(idx_data) + len(idx_pilots)
	if n_active == 0:
		raise ValueError("No active subcarriers")
	x_n = np.fft.ifft(X) * np.sqrt(N)
	if normalize:
		x_n = x_n * np.sqrt(N / n_active)

	# Cyclic prefix (guard L == 0 explicitly; x[-0:] would be the whole symbol)
	L = int(round(N * CP))
	if L < 0 or L > N:
		raise ValueError("CP must be between 0 and 1")
	x_n = np.concatenate((x_n[N - L:], x_n))

	if return_sequence:
		return x_n, sequence
	return x_n


################################################################################
def get_OFDM_frame(N, K, CP, M,
				   *,
				   sps=1,
				   pilot_spacing=4,
				   num_nulls_dc=1,
				   num_nulls_lower=1,
				   num_nulls_upper=1,
				   kind="qam",
				   pilot_mode="fixed",
				   pilot_seed=0,
				   normalize=True,
				   rng=None,
				   return_info=False,
				   simple=False):
	"""
	Return the complex baseband time-domain samples of one OFDM frame
	(N back-to-back OFDM symbols, each with its own CP).

	Parameters
	----------
	N
		Number of OFDM symbols

	K, CP, M, sps, pilot_spacing, num_nulls_*, kind, pilot_mode, pilot_seed,
	normalize
		See get_OFDM_symbol

	rng
		numpy Generator, integer seed, or None. One generator is shared by
		all symbols, so a seed makes the whole frame reproducible.

	return_info
		Also return a dict of ground truth for scoring estimators/classifiers:
		K, sps, fft_len, cp_len, symbol_len, M, kind, constellation,
		sequences (N x K frequency-domain symbols, FFT order),
		idx_data, idx_pilots, idx_nulls
	
	simple
		Create a basic OFDM frame without any nulls or pilots

	Returns
	-------
	frame
		Concatenated time-domain samples

	info
		(only if return_info) ground-truth dict
	"""
	rng = _get_rng(rng)
	symbols = []
	sequences = []

	# Set parameters for simple frame
	if simple:
		pilot_mode = 'random' # same as data symbols
		num_nulls_dc = 0
		num_nulls_lower = 0
		num_nulls_upper = 0
		


	for _ in range(N):
		x, seq = get_OFDM_symbol(
			K, CP, M,
			sps=sps,
			pilot_spacing=pilot_spacing,
			num_nulls_dc=num_nulls_dc,
			num_nulls_lower=num_nulls_lower,
			num_nulls_upper=num_nulls_upper,
			kind=kind,
			pilot_mode=pilot_mode,
			pilot_seed=pilot_seed,
			normalize=normalize,
			rng=rng,
			return_sequence=True)
		symbols.append(x)
		sequences.append(seq)

	frame = np.concatenate(symbols)

	if not return_info:
		return frame

	idx_data, idx_pilots, idx_nulls = get_subcarrier_indices(
		K, pilot_spacing,
		num_nulls_dc=num_nulls_dc,
		num_nulls_lower=num_nulls_lower,
		num_nulls_upper=num_nulls_upper)
	fft_len = K * sps
	cp_len = int(round(fft_len * CP))
	info = {
		"K": K, "sps": sps, "fft_len": fft_len, "cp_len": cp_len,
		"symbol_len": fft_len + cp_len, "M": M, "kind": kind,
		"constellation": get_constellation(M, kind),
		"sequences": np.array(sequences),
		"idx_data": idx_data, "idx_pilots": idx_pilots, "idx_nulls": idx_nulls,
	}
	return frame, info
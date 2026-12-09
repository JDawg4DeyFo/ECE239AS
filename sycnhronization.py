# File: synchronization.py
# Author: Jacob Dennon
# Date: December 1st, 2026
# Description: This file defines all the proposed methods for blind OFDM symbol
# synchronization. --> correction of CFO and timing offsets
import numpy as np

################################################################################
def cp_statistics(frame, N, Ns, M):
	"""
	Lag-N CP statistics averaged over M OFDM symbols.

	Parameters
	----------
	frame
		Received samples (arbitrary start). Needs at least M*Ns + N samples.

	N
		Useful symbol length (FFT size)

	Ns
		Symbol length (N + Ncp)

	M
		Number of OFDM symbols to average over

	Returns
	-------
	Psi
		(Ns,) complex. Psi[n] = (1/M) sum_m y_m[n] y*_m[n + N]

	Phi
		(Ns,) real. Phi[n] = (1/M) sum_m (|y_m[n]|^2 + |y_m[n + N]|^2) / 2
	"""
	if len(frame) < M * Ns + N:
		raise ValueError(f"Need at least M*Ns + N = {M * Ns + N} samples, "
						 f"got {len(frame)}")
	a = frame[:M * Ns]
	b = frame[N:N + M * Ns]          # the sample N positions later (lag N, not Ns)

	psi = (a * np.conj(b)).reshape(M, Ns)
	phi = (0.5 * (np.abs(a) ** 2 + np.abs(b) ** 2)).reshape(M, Ns)
	return psi.mean(axis=0), phi.mean(axis=0)


def _circular_window_sum(x, length):
	"""S[r] = sum_{k=0}^{length-1} x[(r + k) % len(x)], for every r at once."""
	if length <= 0:
		return np.zeros(len(x), dtype=x.dtype)
	xx = np.concatenate((x, x[:length - 1]))
	c = np.concatenate(([0], np.cumsum(xx)))
	return c[length:length + len(x)] - c[:len(x)]


################################################################################
def estimate_gamma_th(Psi, Phi, Ncp):
	"""
	Signal fraction of the received power
	"""
	S_psi = np.abs(_circular_window_sum(Psi, Ncp))
	S_phi = _circular_window_sum(Phi, Ncp)
	r = np.argmax(S_psi)                       # rough CP position
	return float(np.clip(S_psi[r] / S_phi[r], 0.0, 1.0))


################################################################################
def chaudhari_timing_function(Psi, Phi, Ncp, gamma_th):
	"""
	Returns equation (28) from Chaudhari (2022) over r1 and r2

	Parameters
	----------
	Psi, Phi
		Output of cp_statistics

	Ncp
		Cyclic prefix length

	gamma_th
		Signal fraction sigma_t^2 / sigma_y^2

	Returns
	-------
	G
		(Ns, Ncp) array
	"""
	Ns = len(Psi)
	g = gamma_th ** 2
	G = np.empty((Ns, Ncp))
	for r2 in range(Ncp):
		length = Ncp - r2
		# window for r1 starts at r1 + r2: shift the window sums by r2
		S_psi = np.roll(_circular_window_sum(Psi, length), -r2)
		S_phi = np.roll(_circular_window_sum(Phi, length), -r2)
		G[:, r2] = np.abs(S_psi) - g * S_phi
	return G


def chaudhari_sto(frame, Nu, Ns, M, *, gamma_th=None, return_G=False):
	"""
	Joint STO and channel length estimate, Eq. (29).

	Parameters
	----------
	frame
		Received samples (arbitrary start)

	N, Ns
		Useful and full symbol lengths (Ncp = Ns - N)

	M
		Number of OFDM symbols to average over

	gamma_th
		Signal fraction sigma_t^2 / sigma_y^2. None = estimate from the CP.

	return_G
		Also return the (Ns, Ncp) timing function

	Returns
	-------
	theta_hat
		CP start of the first symbol, 0 <= theta_hat < Ns

	L_hat
		Number of ISI-affected CP samples (channel length estimate). Weak late
		taps may not be detected, so L_hat can be shorter than the true length.
	"""
	Ncp = Ns - Nu
	Psi, Phi = cp_statistics(frame, Nu, Ns, M)
	if gamma_th is None:
		gamma_th = estimate_gamma_th(Psi, Phi, Ncp)

	G = chaudhari_timing_function(Psi, Phi, Ncp, gamma_th)
	theta_hat, L_hat = np.unravel_index(np.argmax(G), G.shape)

	if return_G:
		return int(theta_hat), int(L_hat), G
	return int(theta_hat), int(L_hat)


################################################################################
def chaudhari_cfo(frame, N, Ns, M, theta, L):
	"""
	CFO estimate, Eq. (27): -angle(Psi[n]) / (2 pi) over the CP window.

	The per-sample estimates are combined by taking the angle of the summed
	Psi (all Psi[n] in the CP share the phase -2*pi*eps), which avoids phase
	wrapping that averaging angles directly would suffer near eps = +-0.5.

	Parameters
	----------
	frame
		Received samples (same frame used for chaudhari_sto)

	N, Ns, M
		As in chaudhari_sto

	theta, L
		Output of chaudhari_sto

	Returns
	-------
	eps_hat
		CFO in units of the subcarrier spacing, in [-0.5, 0.5)
	"""
	Ncp = Ns - N
	Psi, _ = cp_statistics(frame, N, Ns, M)
	idx = (theta + np.arange(Ncp + L)) % Ns
	return float(-np.angle(np.sum(Psi[idx])) / (2 * np.pi))
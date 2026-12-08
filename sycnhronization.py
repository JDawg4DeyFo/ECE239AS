# File: synchronization.py
# Author: Jacob Dennon
# Date: December 1st, 2026
# Description: This file defines all the proposed methods for blind OFDM symbol
# synchronization. --> correction of CFO and timing offsets
import numpy as np


def _chaudhari_psi(frame, N, Ns, M):
	"""
	Defines psi averaged over M OFDM symbols for use in calculted Equation (27) 
	in Chaudhari (2022).

	Parameters
	----------
	frame
		OFDM frame

	N
		Useful symbol length
	
	Ns
		symbol lenth

	M
		Number of OFDM symbols to average over

	theta
		timing offset

	L
		channel length

	Returns
	-------
	psi[n]
		psi, yo. average of all psi_m
	"""

	a = frame[:M * Ns]
	b = frame[Ns: (M + 1)*Ns]

	psi = (a * np.conj(b)).reshape(M, Ns)

	return np.mean(psi, axis=0)

def chaudhari_cfo(frame, info, M, theta, L):
	"""
	Returns an estimate of carrier frequency offset as defined by Chaudhari
	(2022)

	Parameters
	----------
	frame
		OFDM frame

	info
		dictionary of known frame info
	
	M
		Number of OFDM symbols to average over

	Returns
	-------
	epsilon_hat
		CFO Guess
	"""

	Ncp = info["cp_len"]
	psi = _chaudhari_psi(frame, info, M, L)[theta:theta + L +Ncp] # only need this range for cfo
	epsilon_hat = (1 / (Ncp + L)) * np.sum(np.angle(psi))


	epsilon_hat = 0
	return epsilon_hat

def _chaudhari_G():
	"""
	"""

	return G

def chaudhari_sto():
	"""
	Returns an estimate of symbol timing offset

	Parameters
	----------

	"""

	
	theta = 0
	L = 0
	return theta, L
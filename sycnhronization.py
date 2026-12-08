# File: synchronization.py
# Author: Jacob Dennon
# Date: December 1st, 2026
# Description: This file defines all the proposed methods for blind OFDM symbol
# synchronization. --> correction of CFO and timing offsets
import numpy as np
import modulation_classification

# I don't even think we need this function
# def _chaudhari_ym(frame, Ns, M):
# 	"""
# 	Return the value of y[n] averaged over M OFDM symbols

# 	Parameters
# 	----------
# 	frame
# 		OFDM frame

# 	Ns
# 		Symbol length

# 	M 
# 		Number of OFDM symbols to average over

# 	Returns
# 	-------
# 	ym
# 		array of size Ns
	
# 	"""

# 	# probably a better way to do this
# 	ym = np.zeros(Ns, dtype = complex)

# 	for i in range(Ns):
# 		ym[i] = frame[i:i + (Ns * M):Ns]

# 	return ym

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

def chaudhari_timing_function(frame, Ns, Ncp, M):
	"""
	Returns equation (28) from Chaudhari (2022) over r1 and r2

	Parameters
	----------
	frame
		OFDM frame
	
	Ns
		symbol length

	Ncp
		cyclic prefix length

	M
		Number of OFDM symbols to average over

	Returns
	-------
	G
		2D timing function over r1 and r2

	"""

	# Get psi and phi
	psi = _chaudhari_psi(frame, Ns - Ncp, Ns, M)
	phi = np.real(psi)

	# energy term
	sigma_y2 = np.mean(np.abs(frame)**2) #sig var
	sigma_w2 = modulation_classification._wang_noise_var_cp(frame, Ns- Ncp, Ncp) # noise var
	sigma_t2 = sigma_y2 - sigma_w2 # signal var without noise
	gamma_TH = sigma_t2 / sigma_y2

	G = np.zeros((Ns, Ncp))

	for r1 in range(Ns):
		for r2 in range(Ncp):
			G[r1][r2] = np.abs(np.sum(psi[r1+r2:r1+Ncp-1])) - gamma_TH * np.sum(phi[r1+r2:r1+Ncp-1])

	return G

def chaudhari_sto(frame, Ns, Ncp, M):
	"""
	Returns an estimate of symbol timing offset

	Parameters
	----------
	frame
		OFDM frame

	Ns
		Symbol length

	Ncp
		Cyclic prefix length

	M
		Number of OFDM symbols to average over

	Returns
	-------
	theta_hat
		Guess for sample timing offset (STO)

	L_hat
		Guess for channel length


	"""

	# get the timing function
	G = chaudhari_timing_function(frame, Ns, Ncp, M)

	# get the idxs
	flatdx = np.argmax(G)
	theta, L = np.unravel_index(flatdx, G.shape)
	return theta, L
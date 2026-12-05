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
import numpy as np
import matplotlib.pyplot as plt
import cvxpy as cp
from Q2 import *
# Define constants
N = 8
theta_max = 30
theta_null = -45
epsilon = 0.1

a_max = get_ula_response(N, np.deg2rad(theta_max))
a_null = get_ula_response(N, np.deg2rad(theta_null))

# Define cvx things
w = cp.Variable(N, complex = True)
# objective
# obj = cp.Minimize(get_ula_gain(N,w,[np.deg2rad(theta_max)])-get_ula_gain(N,w,[np.deg2rad(theta_null)]))
# obj = cp.Maximize(cp.abs(cp.sum(cp.multiply(cp.conj(w), get_ula_response(N, theta_max)))) - cp.abs(cp.sum(cp.multiply(cp.conj(w) , get_ula_response(N, theta_null)))))
# constraint
# constraints = [cp.sum(cp.abs(w)**2) <= 1]
obj = cp.Minimize(cp.norm2(w))
constraints = [cp.sum(cp.multiply(cp.conj(w), a_max)) == 1, 
			   cp.abs(cp.sum(cp.multiply(cp.conj(w), a_null))) <= epsilon]

# Solve the problem
prob = cp.Problem(obj, constraints)
prob.solve()
print("Status: ", prob.status)
print("Optimal value: ", prob.value)
print("Optimal w: ", w.value)

# Plot beam
az = np.linspace(-90, 90, 300)
gain = get_ula_gain(N, w.value, np.deg2rad(az))

plt.figure()
plt.title("30 Degree Steering Gain")
plt.plot(az, np.abs(gain))
plt.xlabel("Azimuth")
plt.ylabel("Gain")
plt.grid(True)

plt.figure()
plt.polar(np.deg2rad(az), np.abs(gain))
plt.title("Convex Beamforming Gain")


plt.show()
'''
PyNMR, J.Maxwell 2021 
'''
'''Fit to Deuteron lineshape, translated to Python by J.Maxwell from C code by C.Dulya.
    "A line-shape analysis for spin-1 NMR signals", C. Dulya et. al., SMC Collaboration, NIM A 398 (1997) 109-125. Originally but now
    '''
'''
Modified by Chhetra(UNH): Complex signal version (absorption + dispersion + phase angle) "Complex deuteron NMR signals", McClellan, Eur. Phys. J. A 61, 176 (2025)
This is based on deuts Library ( this consist of requirements for the future ssRF (holeburning) too) and Michael McClellan's thesis right citation coming up
''' 

import json
import numpy as np
import matplotlib.pyplot as plt
from deuteron_fit2 import DFits2
import deuts

centfreq = 32.69

filename = "example1.json"

with open(filename, "r") as f:
    data = json.load(f)

rawdata = [-1 * float(x) for x in data["phase"]] # negative or + sign  just to flip the NMR shape
baseline = [-1 * float(x) for x in data["baseline"]]

freqs = data["freq_list"]

newRaw = [
    rawdata[i] - baseline[i]
    for i in range(len(freqs))
]

freqs = freqs[5:len(freqs) - 5] # to trimm the data points if there are some bad points at the shoulder
newRaw = newRaw[5:len(newRaw) - 5]

bounds = (
    [centfreq - 0.05, 0.0214, 0.01, 0.001, 1, 0, -0.5, -100, -1000, -1000, -100000],
  [centfreq + 0.05, 0.03, 0.5, 0.5, 3, 0.1, 0.5, 100, 1000, 1000, 100000]) 
   # r is >1 for positive 1 to 3, and that for the negative is 0.001 to 0.9 


#bounds = (
   #[centfreq - 0.05, 0.0214, 0.01, 0.001, 0.001, 0, -0.5, -100, -1000, -1000, -100000],
   #[centfreq + 0.05, 0.03, 0.5, 0.5, 0.9, 0.1, 0.5, 100, 1000, 1000, 100000]) 
    # r for the negative is 0.001 to 0.9 

fit = DFits2(freqs, newRaw, None, bounds)

p = fit.popt
err = fit.errors

print("Larmor frequency =", p[0], "±", err[0])
print("Quadrupole frequency =", p[1], "±", err[1])
print("A =", p[2])
print("eta =", p[3])
print("r =", p[4])
print("scale =", p[5])
print("phase =", p[6])

coobic = [fit.cubic(x) for x in freqs]
cube_subt = [newRaw[i] - coobic[i] for i in range(len(freqs))]

fit_curve = [fit.fit_function(x) for x in freqs]

plt.figure()
plt.scatter(freqs, newRaw, label="Signal", color="black")
plt.scatter(freqs, coobic, label="Cubic", color="blue")
plt.legend()
plt.show()

plt.figure()
plt.plot(freqs, cube_subt, label="Data", color="blue")
plt.plot(freqs, fit_curve, label="Fit", color="red")
plt.legend()
plt.show()

P = fit.polarization()
Q = fit.tensor_polarization()

Perr = fit.polarization_error()
Qerr = fit.tensor_error()

print("P =", 100 * P, "±", Perr, "%")
print("Q =", 100 * Q, "±", Qerr, "%")

STD = 0.0009863614666752998
chisq = deuts.chisq_red(cube_subt, fit_curve, STD)
print("Reduced chi-squared =", chisq)

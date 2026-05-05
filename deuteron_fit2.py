
'''
PyNMR, J.Maxwell 2021 
'''
'''Fit to Deuteron lineshape, translated to Python by J.Maxwell from C code by C.Dulya.
    "A line-shape analysis for spin-1 NMR signals", C. Dulya et. al., SMC Collaboration, NIM A 398 (1997) 109-125. Originally https://github.com/jdmax/jlab_pynmr and now 
    '''
'''
Modified by Chhetra(UNH): Complex signal version (absorption + dispersion + phase angle) "Complex deuteron NMR signals", McClellan, Eur. Phys. J. A 61, 176 (2025)
This is based on deuts Library ( this consist of requirements for the future ssRF (holeburning) too), and M. McClellan, Ph.D. thesis, Uninversity of New Hampshire, 2026

''' 
import numpy as np
import deuts
from scipy.optimize import curve_fit

class DFits2:
   
    def __init__(self, freqs, signal, p0, bounds):
        self.freqs = freqs
        self.signal = signal

        self.result = curve_fit(
            deuts.deut_real_cube_Xi,
            freqs,
            signal,
             p0=p0,
            maxfev=100000,
            bounds=bounds
        )

        self.popt = self.result[0]
        self.pcov = self.result[1]
        self.errors = np.sqrt(np.diag(self.pcov))

    def omegaD(self):
        return self.popt[0]

    def omegaQ1(self):
        return self.popt[1]

    def A(self):
        return self.popt[2]

    def eta(self):
        return self.popt[3]

    def r(self):
        return self.popt[4]

    def scale(self):
        return self.popt[5]

    def phase(self):
        return self.popt[6]

    def cubic_params(self):
        return self.popt[7:11]

    def polarization(self):
        r = self.r()
        return deuts.ratio_method(r)

    def tensor_polarization(self):
        r = self.r()
        return deuts.ratio_tensor(r)

    def polarization_error(self):
        return 100 * deuts.ratioPderiv(self.r()) * self.errors[4]

    def tensor_error(self):
        return 100 * deuts.ratioQderiv(self.r()) * self.errors[4]

    def cubic(self, x):
        x3, x2, x1, x0 = self.cubic_params()
        return deuts.cubic(x, x3, x2, x1, x0)

    def fit_function(self, x):
        return deuts.deut_real_Xi(
            x,
            self.omegaD(),
            self.omegaQ1(),
            self.A(),
            self.eta(),
            self.r(),
            self.scale(),
            self.phase()
        )

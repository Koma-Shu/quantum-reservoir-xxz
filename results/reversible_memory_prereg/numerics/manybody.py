"""Exact 2^L density-matrix simulation of the reset + XX + dephasing chain, with sampled shots."""
import numpy as np, scipy.linalg as sla
class Chain:
    def __init__(self, L, g, t=1.0):
        self.L = L; D = 2**L; bits = (np.arange(D)[:, None] >> np.arange(L-1, -1, -1)) & 1; self.Z = 1.0-2*bits
        H = np.zeros((D, D))                         # sum_j (XX+YY)/2 : swaps 01<->10 with amplitude 1
        for j in range(L-1):
            a = np.where(bits[:, j] != bits[:, j+1])[0]; b = a ^ ((1 << (L-1-j)) | (1 << (L-2-j))); H[a, b] = 1
        e, W = np.linalg.eigh(H); self.U = (W*np.exp(-1j*t*e))@W.T
        ham = (bits[:, None, :] != bits[None]).sum(-1); self.D = np.exp(-g/2*ham)   # each dephased site gives exp(-g/2)
        self.d2 = D//2
    def step(self, rho, a):
        r = rho[:self.d2, :self.d2]+rho[self.d2:, self.d2:]
        full = np.zeros_like(rho, dtype=complex); full[:self.d2, :self.d2] = r*(1+a)/2; full[self.d2:, self.d2:] = r*(1-a)/2
        return self.D*(self.U@full@self.U.conj().T)
    def z(self, rho): return self.Z.T@np.diag(rho).real

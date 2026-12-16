from scipy import constants as const
from . import mes
import numpy as np
from scipy.linalg import eigh


class Schrodinger:
    def __init__(self, *, data, mes: mes.Mapper, a, V=.1, mass=.067 * const.m_e):
        self.A0 = const.physical_constants["Bohr radius"][0]
        self.mes = mes
        self.data = data
        self.V = V * self.data.si.V
        self.m = mass / const.m_e
        self.a = a.to(self.data.si.meter) / (self.A0 * self.data.si.meter)

    def s(self):
        points, weights = np.polynomial.legendre.leggauss(4)
        ksi1, ksi2 = np.meshgrid(points, points, indexing="ij")
        W = np.outer(weights, weights)
        H = np.array([self.mes.h(i, ksi1, ksi2) for i in range(9)])

        S = np.einsum("ab,jab,iab->ji", W, H, H)

        return (self.a**2 / 4) * S

    def k(self):
        t = self.mes.t()
        return t / (2 * self.m)
    def u(self, *, k, d): 
        # 4x4 Gauss points & weights (matching mes.p / mes.w ordering)
        points  = np.array([self.mes.p(i) for i in range(4)])
        weights = np.array([self.mes.w(i) for i in range(4)])
        ksi1, ksi2 = np.meshgrid(points, points, indexing="ij")   # (4,4)

        # x, y at all 16 Gauss points in one shot
        x_all = self.mes.x(k=k, ksi=(ksi1, ksi2))                 # (4,4) Quantity
        y_all = self.mes.y(k=k, ksi=(ksi1, ksi2))                 # (4,4) Quantity

        # phi at all 16 points in one shot (phiXY broadcasts/ravels internally)
        phi = self.mes.phiXY(d=d, x=x_all, y=y_all).magnitude.reshape(4, 4)

        # shape functions at all 16 points: h() is already vectorized
        H = np.stack([self.mes.h(i, ksi1, ksi2) for i in range(9)], axis=-1)  # (4,4,9)

        W = np.outer(weights, weights)                            # (4,4)

        u = np.einsum("ln,ln,lni,lnj->ij", phi, W, H, H)          # (9,9)

        return (self.a.magnitude**2 / 4) * u * self.data.si.V     # (9,9) Quantity in V

    def SH(self):
        d = self.mes.solve(vmax=self.V)
        H = np.zeros((self.data.N, self.data.N)) * self.data.si.V
        S = np.zeros((self.data.N, self.data.N))
        s = self.s()
        k = self.k()
        for n in range(self.data.M):
            v = self.u(k=n, d=d)
            for i in range(9):
                for j in range(9):
                    S[self.data.nodesMap[n, i], self.data.nodesMap[n, j]] += s[i,j]
                    H[self.data.nodesMap[n, i], self.data.nodesMap[n, j]] += k[i,j] * self.data.si.V + v[i,j]
        return (S, H)
    def SH_bc(self):
        S, H = self.SH()
        edge = self.data.nodesEdge != 0
        S[edge, :] = 0
        S[:, edge] = 0
        S[edge, edge] = 1

        H[edge, :] = 0 * self.data.si.V
        H[:, edge] = 0 * self.data.si.V
        H[edge, edge] = -1410 * self.data.si.V

        return (S, H)
    def solve(self):
        S, H = self.SH_bc()
        E, c = eigh(H, S)
        c = c.T

        mask = E > 0
        E = E[mask]
        c = c[mask]
        return (E, c)

from scipy import constants as const
from . import mes
import numpy as np


class Schrodinger:
    def __init__(self, *, data, mes: mes.Mapper, a, V=.1, mass=0.67 * const.m_e):
        self.A0 = const.physical_constants["Bohr radius"][0]
        self.mes = mes
        self.data = data
        self.V = V * self.data.si.V
        self.m = mass / const.m_e
        self.a = a.to(self.data.si.meter) / (self.A0 * self.data.si.meter)

    def s(self, i, j):
        points, weights = np.polynomial.legendre.leggauss(4)
        ksi1, ksi2 = np.meshgrid(points, points, indexing="ij")
        W = np.outer(weights, weights)
        H = np.array([self.mes.h(i, ksi1, ksi2) for i in range(9)])

        S = np.einsum("ab,jab,iab->ji", W, H, H)

        return (self.a**2 / 4) * S

    def k(self):
        t = self.mes.t()
        return t / (2 * self.m)

    def __u(self, k, i, j):
        u = 0
        d = self.mes.solve(vmax=self.V)
        for l in range(4):
            pl = self.mes.p(l)
            for n in range(4):
                pn = self.mes.p(n)
                p = (pl, pn)
                u += (
                    self.mes.phiXY(
                        d=d,
                        x=self.mes.x(k=k, ksi=p),
                        y=self.mes.y(k=k, ksi=p),
                    )
                    * self.mes.w(l)
                    * self.mes.w(n)
                    *self.mes.h(i, pl, pn)
                    *self.mes.h(j, pl, pn)
                )

        return self.a**2 / 4 * u
    def u(self, k):
        u = np.zeros((9,9)) * self.data.si.V
        for i in range(9):
            for j in range(9):
                print(i,j)
                u[i,j] = self.__u(k=k, i=i, j=j)[0]

        return u

import numpy as np
import matplotlib.tri as mtri
import matplotlib.pyplot as plt


class Mapper:
    def __init__(self, *, data, delta=1e-5):
        self.data = data
        self.delta = delta
        self.__p = np.array(
            [
                -np.sqrt(3 / 7 - 2 / 7 * np.sqrt(6 / 5)),
                np.sqrt(3 / 7 - 2 / 7 * np.sqrt(6 / 5)),
                np.sqrt(3 / 7 + 2 / 7 * np.sqrt(6 / 5)),
                -np.sqrt(3 / 7 + 2 / 7 * np.sqrt(6 / 5)),
            ]
        )
        self.__h = np.array(
            [
                self.h1,
                self.h2,
                self.h3,
                self.h4,
                self.h5,
                self.h6,
                self.h7,
                self.h8,
                self.h9,
            ]
        )

    def x(self, *, k, ksi):
        """
        k is a TRANSLATED node number
        """
        return np.sum(
            [
                self.data.nodes[self.data.nodesMap[k, i], 0] * Mapper.gi(i=i, ksi=ksi)
                for i in range(4)
            ]
        )

    def x(self, *, k, ksi):
        """
        k is a TRANSLATED node number
        """
        return np.sum(
            [
                self.data.nodes[self.data.nodesMap[k, i], 1] * Mapper.gi(i=i, ksi=ksi)
                for i in range(4)
            ]
        )

    @staticmethod
    def gi(*, i, ksi):
        if i == 0:
            return Mapper.g1(ksi)
        elif i == 1:
            return Mapper.g2(ksi)
        elif i == 2:
            return Mapper.g3(ksi)
        elif i == 3:
            return Mapper.g4(ksi)

    @staticmethod
    def g1(epsilon):
        return Mapper.f1(epsilon[0]) * Mapper.f1(epsilon[1])

    @staticmethod
    def g2(epsilon):
        return Mapper.f2(epsilon[0]) * Mapper.f1(epsilon[1])

    @staticmethod
    def g3(epsilon):
        return Mapper.f1(epsilon[0]) * Mapper.f2(epsilon[1])

    @staticmethod
    def g4(epsilon):
        return Mapper.f2(epsilon[0]) * Mapper.f2(epsilon[1])

    @staticmethod
    def f1(epsilon):
        return (1 - epsilon) / 2

    @staticmethod
    def f2(epsilon):
        return (1 + epsilon) / 2

    @staticmethod
    def q1(ksi):
        return ksi * (ksi - 1) / 2

    @staticmethod
    def q2(ksi):
        return (1 - ksi) * (ksi + 1)

    @staticmethod
    def q3(ksi):
        return (ksi) * (ksi + 1) / 2

    @staticmethod
    def h1(ksi1, ksi2):
        return Mapper.q1(ksi1) * Mapper.q1(ksi2)

    @staticmethod
    def h2(ksi1, ksi2):
        return Mapper.q3(ksi1) * Mapper.q1(ksi2)

    @staticmethod
    def h3(ksi1, ksi2):
        return Mapper.q1(ksi1) * Mapper.q3(ksi2)

    @staticmethod
    def h4(ksi1, ksi2):
        return Mapper.q3(ksi1) * Mapper.q3(ksi2)

    @staticmethod
    def h5(ksi1, ksi2):
        return Mapper.q2(ksi1) * Mapper.q1(ksi2)

    @staticmethod
    def h6(ksi1, ksi2):
        return Mapper.q3(ksi1) * Mapper.q2(ksi2)

    @staticmethod
    def h7(ksi1, ksi2):
        return Mapper.q1(ksi1) * Mapper.q2(ksi2)

    @staticmethod
    def h8(ksi1, ksi2):
        return Mapper.q2(ksi1) * Mapper.q3(ksi2)

    @staticmethod
    def h9(ksi1, ksi2):
        return Mapper.q2(ksi1) * Mapper.q2(ksi2)

    def h(self, i, ksi1, ksi2):
        return self.__h[i](ksi1, ksi2)

    @staticmethod
    def w(n):
        if n in [0, 1]:
            return (18 + np.sqrt(30)) / 36
        elif n in [2, 3]:
            return (18 - np.sqrt(30)) / 36
        else:
            raise ValueError("n out of range")

    def p(self, n):
        return self.__p[n]

    def dhidksi2(self, *, j, l, n):
        return (
            self.h(i=j, ksi1=self.p(l), ksi2=(self.p(n) + self.delta))
            - self.h(i=j, ksi1=self.p(l), ksi2=(self.p(n) - self.delta))
        ) / (2 * self.delta)

    def dhidksi1(self, *, j, l, n):
        return (
            self.h(i=j, ksi1=self.p(l) + self.delta, ksi2=(self.p(n)))
            - self.h(i=j, ksi1=self.p(l) - self.delta, ksi2=(self.p(n)))
        ) / (2 * self.delta)

    def tij(self, i, j):
        return np.sum(
            [
                np.sum(
                    [
                        self.w(l)
                        * self.w(n)
                        * (
                            self.dhidksi1(j=j, l=l, n=n) * self.dhidksi1(j=i, l=l, n=n)
                            + self.dhidksi2(j=j, l=l, n=n)
                            * self.dhidksi2(j=i, l=l, n=n)
                        )
                        for n in range(4)
                    ]
                )
                for l in range(4)
            ]
        )

    def t(self):
        return np.array([[self.tij(i=i, j=j) for i in range(9)] for j in range(9)])

    def T(self):
        result = np.zeros((self.data.N, self.data.N))
        for i in range(self.data.M):
            for i1 in range(9):
                for i2 in range(9):
                    result[
                        self.data.nodesMap[i, i1],
                        self.data.nodesMap[i, i2],
                    ] += self.tij(i=i1, j=i2)

        return result

    def T_with_BC(self):
        T = self.T().copy()
        boundary = np.where(self.data.nodesEdge != 0)
        T[boundary, :] = 0
        T[boundary, boundary] = 1
        return T

    def solve(self, *, vmax):
        p = self.data.V(vmax=vmax)
        p[np.isnan(p)] = 0 * self.data.si.V
        # p = p.astype(float)
        T = self.T_with_BC()
        d = np.linalg.solve(T, p.magnitude) * p.units  # T is dimensionless
        return d
    def phi(self, *, d, m, ksi):
        nodes = self.data.nodesMap[m, :]  # (n_points, 9)
    
        values = d[nodes]                 # (n_points, 9)
    
        shape = np.stack([
            self.h(i=i, ksi1=ksi[0], ksi2=ksi[1])
            for i in range(9)
        ], axis=-1)                       # (n_points, 9)
    
        return np.sum(values * shape, axis=-1)
    def phiXY(self, *, d, x, y):
        a = self.data.a
        a_mag = a.to(a.units).magnitude
        half = a_mag / 2
    
        nodes = self.data.nodes.to(a.units).magnitude
    
        x_mag = x.to(a.units).magnitude
        y_mag = y.to(a.units).magnitude
    
        x_mag, y_mag = np.broadcast_arrays(x_mag, y_mag)
        x_mag = x_mag.ravel()
        y_mag = y_mag.ravel()
    
        x_grid = np.floor(x_mag / a_mag) * a_mag
        y_grid = np.floor(y_mag / a_mag) * a_mag
    
        candidates = [
            (x_grid + half, y_grid + half),
            (x_grid - half, y_grid + half),
            (x_grid + half, y_grid - half),
            (x_grid - half, y_grid - half),
        ]
    
        n_points = len(x_mag)
    
        nlg = np.full(n_points, -1, dtype=int)
        center_x = np.full(n_points, np.nan)
        center_y = np.full(n_points, np.nan)
    
        tol = 1e-8 * a_mag
    
        # Find central nodes
        for cx, cy in candidates:
            matches = (
                np.isclose(nodes[:, 0, None], cx[None, :],
                           rtol=0, atol=tol) &
                np.isclose(nodes[:, 1, None], cy[None, :],
                           rtol=0, atol=tol)
            )
    
            found = matches.any(axis=0) & (nlg == -1)
    
            nlg[found] = matches.argmax(axis=0)[found]
            center_x[found] = cx[found]
            center_y[found] = cy[found]
    
        if np.any(nlg == -1):
            raise ValueError(
                f"Could not find element centers for points "
                f"{np.where(nlg == -1)[0]}"
            )
    
        # Find corresponding elements (vectorized)
        nodesMap = self.data.nodesMap
    
        element_matches = np.any(
            nodesMap[:, :, None] == nlg[None, None, :],
            axis=1
        )
    
        counts = element_matches.sum(axis=0)
    
        if not np.all(counts == 1):
            raise ValueError(
                f"Central nodes do not uniquely identify elements. "
                f"Match counts: {counts}"
            )
    
        m = element_matches.argmax(axis=0)
    
        # Local coordinates
        ksi = [
            (x_mag - center_x) / half,
            (y_mag - center_y) / half
        ]
    
        return self.phi(d=d, m=m, ksi=ksi)

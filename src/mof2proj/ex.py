from matplotlib import pyplot as plt
import numpy as np
from . import data, mes, schrodinger

magic_number = 27211.4

class Task():
    def __init__(self):
        self.data = data.Data()
        self.mapper = mes.Mapper(data=self.data)
        self.schrodinger = schrodinger.Schrodinger(mes=self.mapper, data=self.data, a=self.data.a, V=100/magic_number)

    def __call__(self):
        self.task12()

    def task1(self):
        plt.plot(self.data.nodes[:,0], self.data.nodes[:,1], marker='o', linestyle='')
        plt.show()
    def task2(self):
        v=self.data.V(5*self.data.si.V)
        plt.scatter(self.data.nodes[:,0], self.data.nodes[:,1], c=v)
        plt.show()
    def task3(self):
        t = self.mapper.t()
        #print(t)
        plt.imshow(t)
        plt.show()
    def task4(self):
        T = self.mapper.T()
        plt.imshow(T)
        plt.show()
    def task5(self):
        T = self.mapper.T_with_BC()
        plt.imshow(T)
        plt.show()
    def task6(self):
        plt.scatter(self.data.nodes[:,0], self.data.nodes[:,1], c=self.mapper.solve(vmax=100*self.data.si.mV))
        plt.show()
    def task7(self):
        d = self.mapper.solve(vmax=100*self.data.si.mV)

        x = np.linspace(-100, 100) * self.data.si.nm

        plt.plot(x, self.mapper.phiXY(d=d, x=x, y=-50*self.data.si.nm+self.data.a), label="odległość a" )
        plt.plot(x, self.mapper.phiXY(d=d, x=x, y=-50*self.data.si.nm+2*self.data.a), label="odległość 2a")
        plt.legend()
        plt.show()
        return d
    def task7b(self, d):
        y = (np.linspace(-50, 50, 200)) * self.data.si.nm
        plt.plot(y, self.mapper.phiXY(d=d, x=0.*self.data.si.nm, y=y), label="x w środku")
        plt.plot(y, self.mapper.phiXY(d=d, x=9.*self.data.si.nm, y=y), label="x=9nm")
        plt.plot(y, self.mapper.phiXY(d=d, x=50.*self.data.si.nm, y=y), label="x=50nm")
        plt.plot(y, self.mapper.phiXY(d=d, x=90.*self.data.si.nm, y=y), label="x=90nm")
        plt.legend()
        plt.grid()
        plt.show()
    def task8(self):
        plt.colorbar(plt.imshow(self.schrodinger.s()))
        plt.show()
    def task8b(self):
        plt.colorbar(plt.imshow(self.schrodinger.k()))
        plt.show()
    def task8c(self):
        d = self.mapper.solve(vmax=100/magic_number*self.data.si.V)
        plt.colorbar(plt.imshow(self.schrodinger.u(k=10, d=d)))
        plt.show()
    def task9(self):
        S, H = self.schrodinger.SH()
        plt.colorbar(plt.imshow(S))
        plt.show()
        return H
    def task9b(self, H):
        plt.colorbar(plt.imshow(H))
        plt.show()
    def task10(self):
        S, H = self.schrodinger.SH_bc()
        plt.colorbar(plt.imshow(S))
        plt.show()
        return H
    def task10b(self, H):
        plt.colorbar(plt.imshow(H))
        plt.show()
    def task11(self):
        E, c = self.schrodinger.solve()
        #x_all = x.reshape((len(x), 1)).repeat(len(x))
        #y_all = y.reshape(1, (len(y))).repeat(len(y))
        nksi = 10
        m = np.linspace(0, 369)
        x = []
        y = []
        psi = []
        for n in range(80):
            for xi in range(nksi):
                for yi in range(nksi):
                    ksi=((xi-5)/5,(yi-5)/5)
                    psi.append(self.mapper.phi(d=c[0],m=n, ksi=ksi))
                    x.append(self.mapper.x(k=n,ksi=ksi))
                    y.append(self.mapper.y(k=n,ksi=ksi))
        #psi = self.mapper.phiXY(d=c[0], x=x_all, y=y_all).reshape(len(x), len(y))

        plt.colorbar(plt.scatter(x,y, c=np.array(psi)*magic_number), label="$\Phi$ [meV]")
        plt.show()
        #fig = plt.figure()
        #ax = fig.add_subplot(111, projection='3d')
        #ax.plot_surface(x.magnitude, y.magnitude, psi)
        #iplt.show()
    def task12(self):
        V = np.linspace(100,1000, 20)
        n = 4
        Es = np.zeros((len(V), n))
        for i in range(len(V)):
            sch = schrodinger.Schrodinger(mes=self.mapper, data=self.data, a=self.data.a, V=V[i]/magic_number)
            E, c = sch.solve()
            Es[i,:] = E[:n]
        for i in range(n):
            plt.plot(V,Es[:,i]*magic_number, label=f'Stan {i}')
        plt.ylabel("E [meV]")
        plt.xlabel("V [meV]")
        plt.legend()
        plt.grid()
        plt.show()

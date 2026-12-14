from matplotlib import pyplot as plt
import numpy as np
from . import data, mes, schrodinger

class Task():
    def __init__(self):
        self.data = data.Data()
        self.mapper = mes.Mapper(data=self.data)
        self.schrodinger = schrodinger.Schrodinger(mes=self.mapper, data=self.data, a=self.data.a)

    def __call__(self):
        self.task10()

    def task1(self):
        plt.plot(self.data.nodes[:,0], self.data.nodes[:,1], marker='o', linestyle='')
        plt.show()
    def task2(self):
        v=self.data.V(5)
        plt.scatter(self.data.nodes[:,0], self.data.nodes[:,1], c=v)
        plt.show()
    def task3(self):
        t = self.mapper.t()
        print(t)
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

        y = (np.linspace(-50, 50, 200)) * self.data.si.nm
        plt.plot(y, self.mapper.phiXY(d=d, x=0.*self.data.si.nm, y=y), label="x w środku")
        plt.plot(y, self.mapper.phiXY(d=d, x=9.*self.data.si.nm, y=y), label="x=9nm")
        plt.plot(y, self.mapper.phiXY(d=d, x=50.*self.data.si.nm, y=y), label="x=50nm")
        plt.plot(y, self.mapper.phiXY(d=d, x=90.*self.data.si.nm, y=y), label="x=90nm")
        plt.legend()
        plt.grid()
        plt.show()
    def task8(self):
        print(self.schrodinger.s())
        plt.imshow(self.schrodinger.s())
        plt.show()
        plt.imshow(self.schrodinger.k())
        plt.show()
        print(self.schrodinger.u(10))
        plt.imshow(self.schrodinger.u(10))
        plt.show()
    def task9(self):
        S, H = self.schrodinger.SH()
        plt.imshow(S)
        plt.show()
        plt.imshow(H)
        plt.show()
    def task10(self):
        S, H = self.schrodinger.SH_bc()
        plt.imshow(S)
        plt.show()
        plt.imshow(H)
        plt.show()

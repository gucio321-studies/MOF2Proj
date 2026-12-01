from matplotlib import pyplot as plt
import numpy as np
from . import data, mes

class Task():
    def __init__(self):
        self.data = data.Data()
        self.mapper = mes.Mapper(data=self.data)

    def __call__(self):
        self.task6()
        self.task7()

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

        plt.plot(x, [ self.mapper.phiXY(d=d, x=xx, y=-50*self.data.si.nm+self.data.a)  for xx in x], label="odległość a" )
        plt.plot(x, [ self.mapper.phiXY(d=d, x=xx, y=-50*self.data.si.nm+2*self.data.a)  for xx in x], label="odległość 2a")
        plt.legend()
        plt.show()

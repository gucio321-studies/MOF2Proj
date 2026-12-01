import numpy as np
import pandas
import pint


class Data:
    def __init__(
        self, *, nodesPosFilePath="data/11.dat", nodesMapFilePath="data/19.dat"
    ):
        self.si = pint.UnitRegistry()
        self.si.setup_matplotlib()
        self.a = 12.5 * self.si.nm
        nodesPos = pandas.read_csv(nodesPosFilePath, sep="\\s\\s+", engine="python")
        nodesPos = nodesPos.sort_values(by="nr")  # make sure nodes are sorted
        numNodes = len(nodesPos["nr"])
        self.nodes = np.column_stack((
            nodesPos["x(nm)"],
            nodesPos["y(nm)"]
        ))*self.si.nm

        self.nodesEdge = nodesPos["indeks brzegu"].to_numpy(dtype=int)

        self.N = len(self.nodes)

        nodesMap = pandas.read_csv(nodesMapFilePath, sep="\\s\\s+", engine="python")
        ni = 9  # TODO: this is hardcoded but probably should not be
        self.nodesMap = np.zeros((int(len(nodesMap['nr elementu "m"']) / ni), ni), dtype=int)
        self.nodesMap[
            nodesMap['nr elementu "m"'].astype(int) - 1,
            nodesMap['lokalny nr węzła "i"'].astype(int) - 1,
        ] = (
            nodesMap['globalny numer węzła "nlg(m,i)"'].astype(int) - 1
        )

        self.M = self.nodesMap.shape[0]
    def V(self, vmax):
        # result = np.full(self.nodes.shape[0], None)
        result = np.full(self.nodes.shape[0], np.nan) * vmax.units
        bottom = np.where(self.nodesEdge==2)
        top = np.where(self.nodesEdge==3)
        side = np.where(self.nodesEdge==1)
        sideY = np.sort(np.unique(self.nodes[side,1].magnitude))*self.si.nm
        result[bottom] = 0 * self.si.V
        result[top] = vmax

        yMin = np.min(self.nodes[side, 1])
        yMax = np.max(self.nodes[side, 1])
        result[side] = vmax * (self.nodes[side,1] - yMin)/(-yMin+yMax)
        return result


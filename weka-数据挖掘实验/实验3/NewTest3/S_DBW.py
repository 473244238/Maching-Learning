import math
import numpy as np

class S_Dbw(object):
    '''
    @: data: n维原始数据
    @：dataclusterIds: data中每一个数据的聚类
    @ centerIdx: 数据中的聚类中心
    '''
    def __init__(self,data,dataClusterIds,centerIdxs=None):
        self.data = data # 原始数据
        self.dataClusterIds = dataClusterIds # 每个数据的簇ID

        if centerIdxs is not None:
            self.enterIdxs = centerIdxs
        else:
            self._getCenterIdxs()

        # 簇的数量
        self.clusterNum = len(self.centerIdxs)

        self.stdev = self._getStdev()

        # 每个簇的密度
        self.clusterDensity = []

        for i in range(self.clusterNum):
            self.clusterDensity.append(self._density(self.data[self.centerIdxs[i]],i))

        # 计算center index

    def _getCenterIdxs(self):
        self.centerIdxs = []
        clusterDataMp = {}
        clusterDataIdxsMp = {}

        for i in range(len(self.data)):
            entry = self.data[i]
            clusterId = self.dataClusterIds[i]
            clusterDataMp.setdefault(clusterId,[]).append(entry)
            clusterDataIdxsMp.setdefault(clusterId,[]).append(i)

        for clusterId in sorted(clusterDataMp.keys()):
            subData = clusterDataMp[clusterId]
            subDataIdxs = clusterDataIdxsMp[clusterId]

            m = len(subData[0]) # 获取特征维数
            n = len(subData) # 获取一个簇中的数据数量

            meanEntry = [0.0]*m # 创建m个全零的向量，用来累计加上特征数量

            for entry in subData:
                meanEntry += entry
            meanEntry = meanEntry/n

            minDist = float("inf")

            centerIdx = 0
            for i in range(len(subData)):
                entry = subData[i]
                idx = subDataIdxs[i]
                dist = self._dist(entry, meanEntry)
                if minDist>dist:
                    centerIdx = idx
                    minDist = dist
            self.centerIdxs.append(centerIdx)

   # 集群内的分散程度（计算所有的簇的综合标准差）
   # 1.初始化 2. 遍历每一个簇，计算其特征方差矩阵 3.对方差矩阵求欧式范数
    def _getStdev(self):
        stdev = 0.0
        for i in range(self.clusterNum):
            # 提取第i个簇的所有样本数据 按列进行特征方差， 每一个元素对应一个方差值
            varMatrix = np.var(self.data[self.dataClusterIds == i], axis=0)
            # 得出所有的标准层指标
            stdev += math.sqrt(np.dot(varMatrix.T,varMatrix))
        stdev = math.sqrt(stdev)/self.clusterNum
        return stdev

   # 统计制定簇中位于中心点邻域内的样本数量
    # 1.提取样本数据 2.遍历样本，统计与中心距离小于全局标准差 3.返回密度计数值
    def _density(self, center, clusterIdx):
        density = 0
        clusterData = self.data[self.dataClusterIds == clusterIdx]
        for i in clusterData:
            if self._dist(i, center) < self.stdev:
                density +=1
        return density

# Dens_bw越小越好， 衡量的是不同簇之间的样本密度
# 有效的聚类应使簇内样本密集，簇间样本稀疏。若簇间密度过高，说明簇边界模糊或存在重叠，聚类效果较差
# Dens_bew=(簇间的密度）/(簇内的密度）
    def _Dens_bw(self):
        variance = 0
        for i in range(self.clusterNum):
            for j in range(self.clusterNum):
              if i == j:
                 continue
              center = self.data[self.centerIdxs[i]] + self.data[self.centerIdxs[j]]/2
              interDensity = self._density(center, i) + self._density(center, j)
              variance += interDensity/max(self.clusterDensity[i], self.clusterDensity[j])
        return variance/ (self.clusterNum*(self.clusterNum-1))
# Scater用来描述每个簇内的平均散射值
# 计算各簇的方差与全局方差的相对比例的平均值
# 若聚类效果较好，簇内样本应高度紧密，方差较小，并趋近于0

    def _Scater(self):
        # thetac: 表示整个数据集的方差
        thetaC = np.var(self.data, axis=0)
        # thetac：表示整个数据集方差的欧式范数
        thetaCNorm = math.sqrt(np.dot(thetaC.T, thetaC))

        thetaSumNorm = 0
        # 求每个簇之间的方差欧式范数之和
        for i in range(self.clusterNum):
            clusterData = self.data[self.dataClusterIds == i]
            theta = np.var(clusterData, axis=0)
            thetaNorm = math.sqrt(np.dot(theta.T,theta))
            thetaSumNorm += thetaNorm

        return (1/self.clusterNum) *(thetaSumNorm/thetaCNorm)

    # 计算 data entry欧拉距离
    def _dist(self, entry1, entry2):
        return np.linalg.norm(entry1-entry2)

    def result(self):
        return self._Dens_bw() + self._Scater()

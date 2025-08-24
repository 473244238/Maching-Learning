import numpy as np
from sklearn import  preprocessing
from sklearn.feature_selection import VarianceThreshold
import time
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
from NewTest3.S_DBW import S_Dbw
from sklearn.mixture import GaussianMixture
from sklearn.cluster import AgglomerativeClustering
# 对数据进行预处理
# 这里我们需要将前4个特征删除
Path = "E:/pycharm/pycharm_code/NewTest3/移动客户数据表.tsv"

# 这里只运行保留小数点的两位数 并且禁止科学技数法
np.set_printoptions(precision=2,suppress=True)

# 读取首行的第一列，并把它作为列标签
row_tag = np.genfromtxt(Path, max_rows=1, dtype=str, delimiter='\t')
print(row_tag[4:])
x_feature = np.genfromtxt(Path, skip_header=1, delimiter='\t')[:,4:]
for i in range(10):
    print(x_feature.tolist()[i])
# 对数据进行归一化处理
scaler = preprocessing.MinMaxScaler()
x_feature = scaler.fit_transform(np.genfromtxt(Path, skip_header=1, delimiter='\t')[:, 4:])
print(x_feature[:10])

#对数据进行特征提取 通过方差对特征提取，方差越大，则独立的特征贡献度就越高
selector = VarianceThreshold(0)
selector.fit(x_feature)
arr = np.argsort(-selector.variances_)
# 输出前20个特征值
for i in range(20):
    print(row_tag[arr[i]], ':', selector.variances_[arr[i]])

# 获取分数前20个特征的数据
row_tag = np.genfromtxt(Path, max_rows=1, dtype=str, delimiter='\t', usecols=arr[:20])
x_feature = scaler.fit_transform(np.genfromtxt(Path, skip_header=1, delimiter='\t', usecols=arr[:20]))

# （1） 采用Kmeans 算法
print("-------------------Kmeans算法开始----------\n")
time_start = time.time()
kmeans = KMeans(n_clusters=14)
kmeans.fit(x_feature)
print('聚类质量：', kmeans.inertia_)
time_end = time.time()
print('聚类运算时间：{:.2f}'.format(time_end-time_start), 's')
print('Silhouette:', silhouette_score(x_feature, kmeans.predict(x_feature), metric='euclidean'))
s_dbw = S_Dbw(x_feature, kmeans.predict(x_feature))
print('S_Dbw', s_dbw.result())


# (2) 采用EM算法
print("----------------------EM算法开始--------------\n")
time_start = time.time()
clunsterNum = 12
Gmm = GaussianMixture(n_components=clunsterNum, covariance_type='full')
Gmm.fit(x_feature)
pre = Gmm.predict(x_feature)
arr = [0 for i in range(clunsterNum)]
for i in range(len(pre)):
    arr[pre[i]] += 1
print('聚类质量：')
print('每个簇的比例数：')
for i in range(clunsterNum):
    print(i, '\t', arr[i], 't', '{:.0%}'.format(arr[i] / len(pre)))
time_end = time.time()
print('聚类运算时间：{:.2f}'.format(time_end-time_start), 's')

print("Sihouette:", silhouette_score(x_feature, pre, metric='euclidean'))
s_dbw = S_Dbw(x_feature, pre)
print('S_Dbw', s_dbw.result())


# (3) 采用层次聚类的算法
print("----------------------层次聚类算法开始--------------\n")
time_start = time.time()
aclnum = 12
Acl = AgglomerativeClustering(n_clusters=10)
Acl.fit(x_feature)
pre = Acl.labels_
arr = [0 for i in range(aclnum)]
for i in range(len(pre)):
    arr[pre[i]] +=1
print('聚类质量：')
print('每个簇的比例数：')
for i in range(aclnum):
    print(i, '\t', arr[i], '\t', '{:.0%}'.format(arr[i] / len(pre)))
time_end = time.time()
print('聚类运算时间 {:.2f}'.format(time_end - time_start), 's')

print('Silhouette:', silhouette_score(x_feature, pre, metric='euclidean'))
s_dbw = S_Dbw(x_feature, pre)
print('S_Dbw', s_dbw.result())
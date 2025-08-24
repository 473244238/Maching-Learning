#   Weka Api分析

TP:模型是正确的，我们预测也是正确的

FP：模型是错误，我们预测是正确的

TN：模型是错误的，我们预测是错误的

FN：模型是正确，我们预测是错误的

**1.查准率：**

P=TP/(TP+FP)

**2.查全率：**

Recall=TP/(TP+FN)

**3.混淆矩阵：**

|          | 实际正类 | 实际负类 |
| -------- | -------- | -------- |
| 预测正类 | TP       | FP       |
| 预测负类 | FN       | TN       |



归一化：归一化是将数据按比例缩放，使其所有特征值落到 **相同的数值范围**（通常是 [0, 1] 或 [-1, 1]）。
在代码中，`MinMaxScaler` 的作用是将每个特征的值线性变换到 **[0, 1]** 区间。



**Scikit-learn的SelectKBest(mutual_info_classif)的实现原理**

1.思想：

互信息：衡量特征与目标变量之间的依赖性
$$
I(X;Y)=∑
​
  
y∈Y
∑
​
 p(x,y)log( 
p(x)p(y)/
p(x,y)
​
 )
$$
P(X,Y)为联合概率发布

p(x)和p(y)为边缘发布

2.步骤：

1.计算每个特征的MI得分

2.选择最高K



**2.Weka的CFS**

1.CFS：

选择与目标变量高度相关，但彼此低相关的特征子集


$$
\text{Merit}_S = \frac{k \cdot \overline{r_{cf}}}{\sqrt{k + k(k-1) \cdot \overline{r_{ff}}}}
$$
k：子集S中的特征数

rcf:特征与目标变量的平均相关性

rff:特征间的平均相关性

目标：最大化分子，最小化分母



**BestFirst搜索策略**

贪心搜索算法，通过启发式方法探索特征子集空间

1.从空子集开始

2.每次迭代生成所有可能得邻接子集

3.用CFS评估每个子集的Merit得分，选择分最高的子集继续扩展

4.当连续N次无改进时停止

例子：

[A,B,C,D]

预测目标：Y

特征与目标的相关性：r(A,Y)=0.8 r(B,Y)=0.6 r(C,Y)=0.4 r(D,Y)=0.2

特征间的相关性：r(A,B)=0.3 r(A,C)=0.1 r(B,D)=0.5

1.第一次

A:0.8

B:0.6

C:0.4

D:0.2

选择A

2.第二次

[A,B]:0.92
[A,C]: 0.82
[A,D]: 0.70

选择[A,B]

3.第三次

[A,B,C]:0.91(没有比A,B高)



## **1.决策树**







![image-20250504155158019](图片/image-20250504155158019.png)

![image-20250504154708550](图片/image-20250504154708550.png)

**熵值：比较分类**

**事件发生概率越大，则熵值越小**
$$
\text{熵} = -\sum_{i=1}^n P_i \ln (P_i)
\$$
$$

$$
\text{Gini系数} = Gini(p) = \sum_{k=1}^K p_k (1-p_k) = 1 - \sum_{k=1}^K p_k^2
$$

基本原则：构造决策树的想法就是随着树的深度增加，节点的熵迅速地降低，熵降低的速度越快越好，我们有望得到一颗理想的决策树。



例子：通过熵值选择根节点



![image-20250504162410900](图片/image-20250504162410900.png)



![image-20250504162430689](图片/image-20250504162430689.png)

**信息增益**



![image-20250505153223233](图片/image-20250505153223233.png)

**决策树的两个剪枝操作**



![image-20250506145028475](图片/image-20250506145028475.png)

## 2.随机森林

![image-20250504162410900](图片/image-20250504162410900.png)

1.第一重随机性：对于样本，有放回的随机选择

2.第二重随机性：对于样本的特征，需要随机的选择

原始的训练集可以有多颗树组成，要验证的测试集可以通过多颗树来得到分类标识。



## 3.贝叶斯算法

![image-20250506185955347](图片/image-20250506185955347.png)



**例子**

![image-20250506190425329](图片/image-20250506190425329.png)

![image-20250506190710027](图片/image-20250506190710027.png)

![image-20250506191624695](图片/image-20250506191624695.png)

**例子：邮件过滤信息**
我们在使用本叶斯算法进行垃圾邮件分类时，其实比较就是比较P(h+|D)和P(h-|D)的大小，如果P(h+|D)大，则表示该邮件更有可能时垃圾邮件，否则更有可能是正常邮件
$$
P(h_+|D) = \frac{P(h_+) \times P(D|h_+)}{P(D)}			
$$

$$
P(h_+|D) = \frac{P(h_+) \times P(D|h_+)}{P(D)}
$$

其中P(D)可以看作是常数，因此简化公式为：


$$
\begin{aligned}
P(h_+|D) &= P(h_+) \times P(D|h_+) \\
P(h_-|D) &= P(h_-) \times P(D|h_-)
\end{aligned}
$$

$$
\begin{aligned}
P(D|h_+) &= \frac{C(d_1|h_+)}{C(h_+)} \times \frac{C(d_2|h_+)}{C(h_+)} \times \dots \times \frac{C(d_n|h_+)}{C(h_+)} \\
P(D|h_-) &= \frac{C(d_1|h_-)}{C(h_-)} \times \frac{C(d_2|h_-)}{C(h_-)} \times \dots \times \frac{C(d_n|h_-)}{C(h_-)}
\end{aligned}
$$





## 4.K均值算法-聚类

**1.了解监督学习和无监督学习**

监督学习：有训练资料中学到或建立一个模式，根据模式推测新的实例，训练资料由输入物件和预期输出所组成

无监督学习：没有给定事先标记过的训练示例，自动对输入的资料进行分类或分群。

![image-20250511115940998](图片/image-20250511115940998.png)

![image-20250511120247478](图片/image-20250511120247478.png)

算法流程：

输入：聚类个数K

step1: 随机选择k个样本作为初始聚类中心C={c1,c2....ck}

step2: 针对数据集中的每个样本xi,分别计算该样本到K个聚类中心的距离，并将其分到距离最小的聚类中心所对应的类中。

step3: 针对每个类别cj,重新计算它的聚类中心

![image-20250511121926006](图片/image-20250511121926006.png)

其中n为类别，cj为包含的数据点的个数

step4: 重复上述两步操作，直到达到某个终止条件

输出： 聚类效果





## 5.期望值最大化-聚类

算法思想： 一种迭代法，用于含有隐变量的概率参数模型的极大似然估计和极大后验概率估计。

隐变量： 比如聚类问题，样本X的特征是可观察到的，其还有一个隐藏属性：所属的类别为Z。 （X，Z）整体式一个完整的观测样本，记为y.

极大似然估计或极大后验概率估计： 比如x表示某个样本，生成具有参数r的模型，

p(x|r)p(r)/p(x)



**Jensen不等式***看证明

![image-20250511164316326](图片/image-20250511164316326.png)



算法推导

![image-20250511165301058](图片/image-20250511165301058.png)



![image-20250511165427386](图片/image-20250511165427386.png)

![image-20250511170254589](图片/image-20250511170254589.png)

![image-20250511204641055](图片/image-20250511204641055.png)

 算法流程：

![image-20250511205342728](图片/image-20250511205342728.png)



![image-20250511205558518](图片/image-20250511205558518.png)

**高斯混合分布**

![img](图片/0686a26a7aaca195004faee807531d79_720.png)

![img](图片/3e23f72a8d9673c3d44e4f4ee0e2ef48_720.png)



## 6.层次聚类算法

**1.自底向上的合并算法**

层次聚类的合并算法通过计算两类数据点的相似性，对所有数据点中最为相似的两个数据点进行组合，并反复迭代这一过程，简单的层次聚类的合并算法是通过计算每一个类别的数据点与所有数据点之间的距离来确定它们之间的相似性，距离越小，相似度越高，并将距离最近的两个数据点或类别进行组合，生成聚类树。

**相似度距离**（基础）
$$
D = \sqrt{(x_1 - y_1)^2 + (x_2 - y_2)^2}
$$



![image-20250515122308791](图片/image-20250515122308791.png)

![image-20250515122321638](图片/image-20250515122321638.png)

![image-20250515122505863](图片/image-20250515122505863.png)



![image-20250515122520897](图片/image-20250515122520897.png)

**两个组合点的距离（三种方法）**

<img src="图片/image-20250515122613857.png" alt="image-20250515122613857" style="zoom:150%;" />



  









## 1.实验1：



```python
import pandas as pd
import numpy as np
import time
from sklearn.preprocessing import MinMaxScaler,KBinsDiscretizer
from sklearn.feature_selection import SelectKBest,mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (classification_report,
                           confusion_matrix,
                           precision_score,
                           recall_score)
from sklearn.preprocessing import LabelEncoder

# 1.数据加载（从CSV文件读取）
def load_data(filepath) :    # 预处理CSV格式的电费回收数据
      try:
        data = pd.read_csv(filepath, encoding='utf-8')
        print("数据加载成功，前5行实例：")
        print(data.head())
        return data
      except Exception as e:
        print(f"文件加载失败：{e}")
        return None

# 2.数据预处理
def preprocess_data(data) :
    # 1.删除对应的队列
    cols_to_drop = data.columns[[0, 1, 6, 7, 9]]
    # 对其进行删除特征后的数据
    data = data.drop(columns=cols_to_drop)
    print(f"\n删除列后的剩余特征：{list(data.columns)}")
    # 检查数据类型
    print("各列数据类型：")
    print(data.dtypes)
    non_numeric_cols = data.select_dtypes(include=['object']).columns
    if len(non_numeric_cols) > 0:
        print(f"发现非数值列，将进行编码：{list(non_numeric_cols)}")
        for col in non_numeric_cols:
            data[col] = LabelEncoder().fit_transform(data[col])



    # 分离特征（X）和目标变量（y) - 假设最后一列是目标变量
    X = data.iloc[:, :-1]
    y = data.iloc[:, -1]

    # 2.数据归一化
    scaler = MinMaxScaler()
    Xnormalized = scaler.fit_transform(X)
    print("\n归一化后的数据实例")
    print(Xnormalized[:5])

    # 3. 特征选择 需要比较一下Weka的CFS子集评估+BestFirst与scikit-learn的top k比较
    selector = SelectKBest(score_func=mutual_info_classif, k=5)
    X_selector = selector.fit_transform(Xnormalized, y)
    print(f"\n选择的特征索引: {selector.get_support(indices=True)}")

    # 4数据离散化
    discretizer = KBinsDiscretizer(n_bins=5, encode='ordinal', strategy='uniform')
    X_discretized = discretizer.fit_transform(X_selector)
    print("\n离散化的数据实例（前五行）：")
    print(X_discretized[:5])
    return X_discretized, y

    # 3. 模型训练与评估
def train_and_evaluate(model, X_train, X_test, y_train, y_test) :
    results = []
    for name, model in model.items():
        print(f"\n{'='*30} {name} 模型{'='*30}")
        start_time = time.time()

        # 训练模型
        model.fit(X_train, y_train)

        # 预测测试集
        y_pred = model.predict(X_test)

        #计算指标
        runtime = time.time()-start_time
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        cm = confusion_matrix(y_test, y_pred)

        #打印结果
        print(f"运行时间：{runtime:.2f}秒")
        print(f"查准率(Precision): {precision:.4f}")
        print(f"查全率(Recall): {recall:.4f}")
        print("\n分类报告：")
        print(classification_report(y_test, y_pred))
        print("\n混淆矩阵：")
        print(cm)

        # 保存结果
        results.append({
            'Model': name,
            'Runtime': runtime,
            'Precision': precision,
            'Recall': recall,
            'Confusion_Matrix': cm
        })
    return pd.DataFrame(results)

# 主程序
if __name__ == "__main__" :
    # 1.加载数据
    data = load_data("电费回收数据.csv")

    # 2.数据预处理
    X, y = preprocess_data(data)

    # 3.划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)

    # 4.定义要比较的模型
    models = {
        "决策树（J48)" :DecisionTreeClassifier(random_state=42),
        "随机森林": RandomForestClassifier(n_estimators=100, random_state=42),
        "神经网络" :MLPClassifier(hidden_layer_sizes=(100,),max_iter=1000,random_state=42),
        "朴素贝叶斯":GaussianNB
    }
    # 5. 训练和评估所有模型
    results = train_and_evaluate(models, X_train, X_test, y_train, y_test)

    # 6. 打印最终比较结果
    print("\n\n" + "=" * 50)
    print("所有模型性能比较：")
    print(results[['Model', 'Runtime', 'Precision', 'Recall']])
```



1.决策树：

![image-20250504130346228](图片/image-20250504130346228.png)



2.随机森林

![image-20250504140114839](图片/image-20250504140114839.png)



3.神经网络模型

![image-20250504140132138](图片/image-20250504140132138.png)



4.朴素贝叶斯

![image-20250504140151972](图片/image-20250504140151972.png)



![image-20250504140208892](图片/image-20250504140208892.png)



结论：根据性能比较，从运行时间出发，决策树>朴素贝叶斯>随机森林>神经网络

使用4个不同的模型对数据进行特征分析，根据特征与目标值的关系，得出不同的评估值，四个模型的评估值是非常相近的，因此我们只对其中一个进行分析。

从检测正例为主：识别正确的概率为65%附近， 漏报的概率的为0.01，真实为1的实例中，我们预测的性能是较好的

从检测反例来说，检测出反例的概率为95%，但是漏报的概率为0.79%,因此4个模型对于检测反例性能是不够良好的。



## 2.实验2:

1.均分根误差（RMSE）

定义： 预测值和真实值差异的平方根，公式为：
$$
RMSE = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2} \quad \text{(均方根误差)}
$$
作用：

反映预测误差的绝对大小，单位与目标变量一致

对异常值敏感，适应于严控误差的场景



2.相对误差

**定义**‌：预测误差绝对值之和与真实值均值偏差绝对值之和的比值，公式为：
$$
RAE = \frac{\sum_{i=1}^n |y_i - \hat{y}_i|}{\sum_{i=1}^n |y_i - \bar{y}|}
$$



```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import KBinsDiscretizer

# 模型评估处理
def evaluate_model(model, model_name, X_train, X_test, y_train, y_test) :
    print(f"\n正在训练 {model_name} 模型")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test,y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test,y_pred)
    print(f"\n{model_name}评估结果：")
    print("-"*40)
    print(f"均方误差（MSE):{mse:.4f}")
    print(f"均方根误差(RMSE):{rmse:.4f}")
    print(f"R的平方值(R2):{r2:.4f}")

    # 如果是随机森林，则输出最重要的特征
    if hasattr(model,'feature_importances_') :
        print("\n特征重要性：")
        importance = pd.DataFrame({
            '特征':X.columns,
            '重要性':model.feature_importances_
        }).sort_values('重要性',ascending=False)
        print(importance)
    return model


# 1. 读取数据
# 假设数据文件是CSV格式，使用pandas读取
try:
    data = pd.read_csv("配网抢修数据.csv", encoding='utf-8')
except:
    data = pd.read_csv("配网抢修数据.csv", encoding='gbk')

# 2.数据预处理
# 删除无用属性
# 假设要删除前两列
data = data.drop(data.columns[[0, 1]],axis=1)

# 归一化
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)
data = pd.DataFrame(scaled_data, columns=data.columns)
print("\n归一化后的数据实例")
print(data[:5])
# 设置目标变量
X = data.iloc[:, :-1] # 所有特征
y = data.iloc[:, -1] # 最后一列作为目标

# 特征选择 （3个最佳的特征）
selector = SelectKBest(score_func=f_regression, k=3)
X_selected = selector.fit_transform(X,y)
# 获取特征得分和排名
feature_scores = pd.DataFrame({
    '特征名': X.columns,
    'F值': selector.scores_,
    'p值': selector.pvalues_
}).sort_values('F值', ascending=False)

print("\n特征得分排名:")
print(feature_scores)

# 离散化处理
discretizer = KBinsDiscretizer(n_bins=5, encode='ordinal',strategy='uniform')
X_discretized = discretizer.fit_transform(X)

# 3.数据分割
X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.4,random_state=0
)

# 4.运用模型进行检测
# 1.随机森林回归
rf = RandomForestRegressor(n_estimators=100, random_state=0)
evaluate_model(rf, "随机森林回归", X_train, X_test, y_train, y_test)

# 2.神经网络回归
mlp = MLPRegressor(hidden_layer_sizes=(100,),max_iter=1000,random_state=0)
evaluate_model(mlp, "神经网络回归", X_train,X_test,y_train,y_test)

# 3.线性回归
lr = LinearRegression()
evaluate_model(lr, "线性回归", X_train, X_test,y_train, y_test)

```

1**.了解整个特征得分排名：**

![image-20250510214039336](图片/image-20250510214039336.png)

F值越高代表，该特征与目标值特征的关系系数就越大。P值代表与目标值无关的可能性



**1.随机森林**

![image-20250510214319195](图片/image-20250510214319195.png)



**2.神经网络回归**

![image-20250510214341392](图片/image-20250510214341392.png)



**3.线性回归**

![image-20250510214415846](图片/image-20250510214415846.png)

结论：

1.随机森林

误差极低，预测与真实值接近

R^2=0.9451 拟合优度优异



2.神经网络

MSE=0.0019 误差差于随机森林，但可在接受范围内

R^2=0.9090 反差离1较远，说明解释能力较弱，从以下几个方面考虑优化

1.隐藏层的节点数

2.迭代次数

3.学习率



3.线性回归

MSE=7.0749 极高，远离理想值，预测完全无效

R^2=-344.9938: 低于0,表面拟合比直接用均值预测更差，存在严重欠拟合

原因：线性回归只会用特征之间的线性系数较大。



## 3.实验3：

代码：**S_DBW指标类**

```python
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
```

**2.三种方法聚类的性能**

```python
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
```



**1.簇为8，10，12，14的实验结果**

**Kmean算法**

![image-20250521234400100](图片/image-20250521234400100.png)



![image-20250521234427152](图片/image-20250521234427152.png)



![image-20250521234448298](图片/image-20250521234448298.png)



![image-20250521234509440](图片/image-20250521234509440.png)



1.Kmean的聚类质量表示训练后的所有样本到簇质心的欧式距离平方和，数值越小代表样本越紧密。图中随着簇的大小增加，聚类质量在减少.

2.Silhouette: 它主要衡量Kmeans的轮廓系数。它主要衡量样本的簇内紧密度和簇间分离度。公式：
$$
s(i) = \frac{b(i) - a(i)}{\max\{a(i), b(i)\}}


  
$$

a(i): 其样本到同簇其他样本的平均距离

b(i):样本到其他簇的样本的最小距离

这里值越接近于1，表示聚类效果越好，而Kmean随着簇增大，值也在接近于1。

3.Sdbw:  簇间的密度与簇内密度之比，因此该值越小越好，图中也是随着簇的增大，Sdbw的值在减小。

公式：
$$
\text{Sdbw} = \text{Scat}(C) + \text{Dens\_bw}(C)
$$
‌**Scat(C)**‌：簇内散射度（反映簇内紧密度）

**Dens_bw(C)**‌：簇间密度（反映簇间分离度）



‌**(1) 簇内散射度（Scat）**
$$
\text{Scat}(C) = \frac{1}{K} \sum_{i=1}^{K} \frac{\|\sigma(v_i)\|}{\|\sigma(X)\|}
$$


- *K*：簇数量。
- σ(vi）：第i*个簇的标准差向量。
- σ(X)：整个数据集的标准差向量

‌**(2) 簇间密度（Dens_bw）**
$$
\text{Dens\_bw}(C) = \frac{1}{K(K-1)} \sum_{i=1}^{K} \sum_{j \neq i} \frac{\text{density}(u_{ij})}{\max\{\text{density}(v_i), \text{density}(v_j)\}}
$$
*u*ij*：簇i*i*和簇j*j*质心连线的中点

density(*uij*)：中点ui邻域内的样本密度

说明簇增大，有利于提高Kmean评估聚类的性能。

**EM算法 8,10,12,14**

![image-20250521234659579](图片/image-20250521234659579.png)

![image-20250521234711723](图片/image-20250521234711723.png)

![image-20250521235732354](图片/image-20250521235732354.png)



![image-20250521235045131](图片/image-20250521235045131.png)



对于EM法，从它的比例分配和两个指标，看出簇越大越好，但是变化的幅度不是很大。



**层次聚类法8,10,12,14：**

8次：

超出内存模块

10次

![image-20250522000455339](图片/image-20250522000455339.png)

对于层次聚类，运算时间较久，但簇超出10之后，就会其他两个簇为0.且小于10，所需要的内存需要足够多，并且计算时间较久。效果不是良好。

## 4.实验4

1.Apriori算法

![img](图片/e85bbef2f6609a236d15bcda7d745f8f_720.png)

```python
import time
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.feature_selection import VarianceThreshold

if __name__=='__main__':
    #1. 读取数据
    data = pd.read_csv('配网抢修数据.csv')
    #2. 数据预处理
    # 删除无用的属性
    data = data.drop(columns=['YMD', 'REGION_ID'])

    #归一化处理
    scaler = MinMaxScaler();
    numeric_cols = data.select_dtypes(include=['float64', 'int64']).columns
    print(f"数值特征: {list(numeric_cols)}")
    data[numeric_cols] = scaler.fit_transform(data[numeric_cols])
    print("\n归一化后数据:\n", data[numeric_cols])

    #特征提取
    selector = VarianceThreshold(threshold=0.05)
    selector_features = selector.fit_transform(data)
    variances = data.var()
    print("特征方差:\n", variances)
    data = data.loc[:, selector.get_support()]
    print("保留的特征:", data.columns.tolist())

    # 离散化
    numeric_cols = data.select_dtypes(include=['float64', 'int64']).columns
    print(f"数值特征: {list(numeric_cols)}")
    for col in numeric_cols:
        data[col] = pd.cut(data[col], bins=5, labels=False)
    print("离散化后示例:")
    print(data[numeric_cols].head())

    # 转为transaction
    te = TransactionEncoder()
    te_ary = te.fit_transform(data.values)
    transactions = pd.DataFrame(te_ary, columns=te.columns_)
    print("事务数据维度:", transactions.shape)
    print(transactions)
    print("\n列名对应关系：", te.columns_)

    for confidence in [0.9, 0.6, 0.4, 0.3, 0.1]:
        print(f"\n>>>>> 当前置信度阈值: {confidence} <<<<<")
        start_time = time.time()

        print(f"\n正在生成频繁项集 (最小支持度=0.1)...")
        frequent_itemsets = apriori(transactions, min_support=0.1, use_colnames=True)
        print(f"生成 {len(frequent_itemsets)} 个频繁项集")
        print(frequent_itemsets)
        print(f"\n正在生成关联规则 (最小置信度={confidence})...")
        rules = association_rules(frequent_itemsets, metric="confidence",
                                  min_threshold=confidence)

        end_time = time.time()
        print(f"\n运行时间: {(end_time - start_time) * 1000:.2f}ms")
        print(f"\n生成 {len(rules)} 条关联规则:")
        print(rules.sort_values(by=['confidence'], ascending=False))
```

1.这里我们使用支持度为0.1，而本实验所采用的数据共有1720行，数据为5个，因此一次，二次。。。多次频繁项集必须超过172个才能被记录进去。

|      | supprot | Itemset |
| :--: | :-----: | :-----: |
|  0   |  0.686  |    0    |
|  1   |  0.570  |    1    |
|  2   |  0.262  |    2    |
|  3   |  0.390  |    3    |
|  4   |  0.791  |    4    |
|  5   |  0.401  |   0 1   |
|  6   |  0.134  |   0 2   |
|  7   |  0.198  |   0 3   |
|  8   |  0.483  |   0 4   |
|  9   |  0.128  |   1 2   |
|  10  |  0.140  |   1 3   |
|  11  |  0.436  |   1 4   |
|  12  |  0.198  |   2 4   |
|  13  |  0.326  |   3 4   |
|  14  |  0.273  |  0 1 4  |
|  15  |  0.140  |  0 3 4  |

这里我们看到每个组合的出现的频率。

**评估的参数**



| 参数               | 说明                                                         | 意义                                                         |
| ------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
| antecdednts        | 前置条件（触发条件的项集）                                   | 3：代表3单独出现       3 5： 代表3和5同时出现                |
| consequents        | 后置条件（预测结果项集）                                     | 4：表示预测商品被购买                                        |
| antecedent support | 前件支持度                                                   | 前件项集出现的频率                                           |
| jaccard            | 杰卡德相似度：交集大小/并集大小                              | 是一种衡量两个集合相似性的指标，广泛应用于关联规则分析，用于评估前置条件和后置条件之间的关系。它的值范围是在【0 1】。系数值越大则样本相似度越高，当集合A，B为空，J（A，B）定义为1 |
| certainty(有错误)  | 置信度-后件支持度                                            | 规则置信度高于后件独立概率，得出正值表明前件对后件有正向影响。得出负值则表面后件出现频繁，规则则是偶然现象 |
| Kulczynsk参数      | <img src="图片/image-20250524105540972.png" alt="image-20250524105540972" style="zoom:200%;" /> | 用于衡量前置条件和后置条件对称相关性的问题，其核心作用就是解决置信度偏高的问题，解决两者支持度较大的问题。解决噪声和偶然性导致 |







**1.置信度为0.9**



只有0条关联规则



**置信度为0.6**



共有9条关联规则

![image-20250524105839105](图片/image-20250524105839105.png)



**置信度为0.4**

共有18条关联规则

![image-20250524105929039](图片/image-20250524105929039.png)



**置信度为0.3**

共有22条关联规则

![image-20250524110010390](图片/image-20250524110010390.png)



**置信度为0.1**

![image-20250524110046495](图片/image-20250524110046495.png)
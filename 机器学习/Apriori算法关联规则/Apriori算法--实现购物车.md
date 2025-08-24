# 1.关联规则的定义

## 含义

**关联分析**：是一种在大规模数据集中寻找有趣关系的非监督学习算法，是利用一些有趣的量度来识别数据库中发现的强规则。这种关系可以有两种形式：频繁项集，关联规则。

**频繁项集**：是经常出现在一块的物品集合，关联规则则暗示两种物品之间可能存在很强的关系。

事务：每一条交易称为一个事务

项：交易的每一个物品称为一个项

项集：包含0或多个项的集合称为项集

K-项集： 包含k各项称为k-项集

前件和后件 对于规则叫前件



## 指标

1.**支持度**

它的含义就是从几个关联的数据集中出现的次数占总数据集的比重，数据出现的概率，一般是在【0 1】之间取值。一般来说，支持度高的数据不一定构成频繁项集，但是支持度太低的数据一定构不成频繁项集。频繁项集的作用就功率掉一些出现次数的数据。

**支持度阀值-----》频繁项集**
$$
\text{Support}(X, Y) = P(XY) = \frac{\text{number}(XY)}{\text{num}(\text{AllSamples})}
$$
2.**置信度**

体现了一个数据出现后，另一个数据出现的概率，或者说是数据的条件概率。一般也是在【0 1】之间取值。

**置信度阀值------》关联规则**
$$
\text{Confidence}(X \rightarrow Y) = P(Y \mid X) = \frac{P(XY)}{P(X)}
$$
**3.提升度**

表示X->Y的置信度与后件Y的支持度之比，我们需要关注取值大于1的条件
$$
\text{Lift}(X \rightarrow Y) = \frac{P(Y \mid X)}{P(Y)} = \frac{\text{Confidence}(X \rightarrow Y)}{P(Y)}
$$


## **算法流程**

![image-20250524121030286](图片/image-20250524121030286.png)

简单框架代码

```
import numpy as np
import pandas as pd
import itertools
 ## 购物篮例子
"""
   函数功能：生成第一个候选项集c1,每一个候选集只有一个item
   :param dataset: 
   :return: 原始的数据集
"""


def create_c1(dataset):
    c1 = set()
    for transaction in dataset:
        for item in transaction:
             c1.add(frozenset([item]))
    return list(c1)

"""
函数功能： 生成满足最小支持的频繁集
参数功能：
   dataset: 原始数据集
   ck: 候选集
   min_support: 给定min_support
   
"""


def create_freq_transaction(dataset, ck, min_support):
    scnt = {} #存放项集及频次
    for transaction in dataset:
        for can in ck: # 遍历候选项集
            if can.issubset(transaction):
                scnt[can] = scnt.get(can,0)+1 # 如果存在其中，则频次加1
    num_transactions = float(len(dataset)) #事务总量
    freq_transaction = [] #频繁项集，如果ck中得不到频繁项集，则返回是一个空的list
    support_data = {} #存放项集以及支持度
    for key in scnt:
        support = scnt[key]/num_transactions
        support_data[key]=support
        if support >=min_support:
            freq_transaction.append(key)
    return support_data,freq_transaction

"""
 函数3：由频繁K项集生成k+1候选集
 参数说明：
 freq_k_transaction 频繁k项集
    这里我们采用频繁k项集，而并非k项集，体现了先验原理，如果一个项集是频繁的，则它所有的子集都是频繁的
    反之，如果一个项集是非频繁的，那么它所有的子集都是非频繁的
"""


def create_ck(freq_transaction):
    ck=[]    # k+1候选项集
    k = len(freq_transaction)
    for i in range(k):
        for j in range(i+1,k):
            t1 = freq_transaction[i]
            t2 = freq_transaction[j]
            t = t1|t2
            if (not t in ck) and (len(t)==len(freq_transaction[0])+1):
                ck.append(t)
    return ck


# 主函数

"""
   函数说明： 生成大于支持度阀值下的频繁项集，以及所有候选集及其支持度
   返回参数：
   support_data : 所有候选项集的支持度字典
   all_freq_transaction: 给定min_support下的所有频繁项集
   :param dataset:
   :param min_support:
   :return:
   """

def apriori(dataset, min_support=0.3):

   # 生成一次频繁项集
   c1 = create_c1(dataset)
   support_data, freq_transaction_1 = create_freq_transaction(dataset, c1, min_support)
   # 生成所有的频繁项集
   All_Frequency_Transaction = [freq_transaction_1]

   # 这里获得最后一个元素  判断最后一个元素是否为空集，如果是空集，则说明没有出现频繁项集了，就可以停止迭代
   while len(All_Frequency_Transaction[-1])>0:
       ck = create_ck(All_Frequency_Transaction[-1])
       support_data_k, freq_transaction_k = create_freq_transaction(dataset, ck, min_support)
       support_data.update(support_data_k) #更新字典，批量增加
       All_Frequency_Transaction.append(freq_transaction_k)
   return support_data, All_Frequency_Transaction;


"""
函数功能： 已知列表frozenlist的所有子集，结果保存到tolist, tolist的元素的格式是frzon
"""
def create_subset(frozenlist, tolist):
    n = len(frozenlist)
    for i in range(1, n + 1):
        for subset in itertools.combinations(frozenlist, i):
            subset_list = list(subset)
            if frozenset(subset_list) not in tolist:
                tolist.append(frozenset(subset_list))
    return None

"""
函数功能： 给定一个频繁项集，得到它子集中所有可能得关联规则，满足置信度阀值的强关联规则保存在rulelist中，
参数说明：h是fre_set的所有子集的集合
提升度大于1

"""


def confidenceLevel(fre_set, h, support_data, rule_list, min_conf):
    for after in h:
        # 转换after为frozenset确保可哈希
        after_fs = frozenset(after) if isinstance(after, str) else frozenset(after)

        # 计算前件(fre_set - after_fs)
        antecedent = fre_set - after_fs

        try:
            # 置信度计算
            conf = support_data[fre_set] / support_data[antecedent]
            # 提升度计算
            lift = support_data[fre_set] / (support_data[antecedent] * support_data[after_fs])

            if conf >= min_conf and lift > 1:
                print(
                    f"{antecedent} => {after_fs}\n"
                    f"前件支持度: {support_data[antecedent]:.3f}\t"
                    f"后件支持度: {support_data[after_fs]:.3f}\n"
                    f"联合支持度: {support_data[fre_set]:.3f}\t"
                    f"置信度: {conf:.3f}\t"
                    f"提升度: {lift:.3f}\n"
                    + "-" * 50
                )
                rule_list.append((antecedent, after_fs, round(conf, 3)))
        except KeyError:
            continue
    return None


"""
运行函数：
函数功能：给定频繁项集下的所有关联规则项
"""

def create_rules(support_data,all_fre_transaction,min_conf=0.5):
    all_rulelist=[]
    for i in range(1,len(all_fre_transaction)):
        for fre_set in all_fre_transaction[i]:
            # 求k项集的所有非空子集，1项集，2项集，3项集到。。。。n-1项集 ，元素为frozenset类型
            fre_list = list(fre_set)
            all_subset=[]
            create_subset(fre_list, all_subset)
            confidenceLevel(fre_set,all_subset,support_data,all_rulelist,min_conf)
    return all_rulelist


if __name__ == '__main__':
    dataset = [['苹果', '香蕉', '橘子'], ['榴莲', '香蕉', '哈密瓜'], ['榴莲', '香蕉', '哈密瓜', '橘子'], ['榴莲', '橘子']]

   # 挖掘频繁项集
    # c1 = create_c1(dataset)
    # print(create_c1(dataset))
    # support_data, freq_items = create_freq_transaction(dataset, c1, 0.1)
    # for item, support in support_data.items():
    #     print(f"{tuple(item)}: {support:.2f}")
    #
    # for item in freq_items:
    #     print(tuple(item))
    # ck =create_ck(freq_items)
    # print(ck)
    # support_data, freq_items = create_freq_transaction(dataset, ck, 0.3)
    # for item, support in support_data.items():
    #     print(f"{tuple(item)}: {support:.2f}")
    #
    # for item in freq_items:
    #     print(tuple(item))
    #
    # c3 = create_ck(freq_items)
    # print(c3)
    # support_data, freq_items = create_freq_transaction(dataset, c3, 0.6)
    # for item, support in support_data.items():
    #     print(f"{tuple(item)}: {support:.2f}")
    #
    # for item in freq_items:
    #     print(tuple(item))
    # support_data, freq_items = apriori(dataset, 0.3)
    # for item, support in support_data.items():
    #    print(f"{tuple(item)}: {support:.2f}")
    #
    # for item in freq_items:
    #      print(tuple(item))


# 关联规则
support_data, all_freq_tranction = apriori(dataset,min_support=0.3)
all_rule_list = create_rules(support_data,all_freq_tranction,min_conf=0.5)
for item, support in support_data.items():
   print(f"{tuple(item)}: {support:.2f}")

for item in all_freq_tranction:
     print(tuple(item))
print(all_rule_list)
```

**购物车实战代码**

```
import numpy as np
import pandas as pd
import itertools
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.pylab import style
from mlxtend.frequent_patterns import apriori  # 挖掘频繁项集
from mlxtend.frequent_patterns import association_rules  # 挖掘关联规则
import os
from wordcloud import WordCloud, ImageColorGenerator
from collections import Counter

style.use('ggplot')

pd.set_option('display.float_format', lambda x: '%.2f' % x)  # 取消科学计数法
plt.rcParams['font.sans-serif'] = ['SimHei']

if __name__ == '__main__':
    pd.set_option('display.max_rows', None)  # 显示所有行
    pd.set_option('display.max_columns', None)  # 显示所有列
    pd.set_option('display.width', 1000)  # 控制台宽度
    pd.set_option('display.max_colwidth', 50)
    # 1.文件分析
    goodsorder = pd.read_csv('GoodsOrder.csv', encoding='gbk')
    # 在一个周期内的商品零售数据，这里没有价格，成本，关联规则挖掘与金额和数量无关，与购买频次有关
    print(goodsorder.head())
    print(goodsorder.info())
    goodtype = pd.read_csv('GoodsTypes.csv', encoding='gbk')
    print(goodtype.head())
    print(goodtype.info())

    print('各商品类别的数量')
    print(goodtype.Types.value_counts())

    print('总购买次数')
    print(len(goodsorder.id.unique()))
    print('每件商品的购买频次')
    print(goodsorder.Goods.value_counts())
    gvc = goodsorder.Goods.value_counts() # 每个商品的购买频次
    ivc = len(goodsorder.id.unique()) # 订单总数量，即购买频次
    gpd = pd.concat([gvc,gvc/ivc],axis=1)
    gpd.columns=['购买频次','购买概率']
    print(gpd.head(10))
    gpd.to_csv('./商品购买频次与概率.csv',index=True,header=True,encoding='gbk')
    plt.figure(figsize=(10,10))
    goodsorder.Goods.value_counts().head(10).sort_values(ascending=True).plot(kind='barh')
    plt.xlabel('商品类别')
    plt.ylabel('销售频次')
    plt.title('商品销售破除TOP10')
    plt.show()


    # 2.分析产品
    data = pd.merge(goodsorder, goodtype)
    print(data.head())

    unique_data = data[["id","Types"]]
    print(unique_data.shape)
    unique_data = unique_data.drop_duplicates() # 为计算每种商品类别的购买频次，需要去重，即如果每次购买商品包含两种水果，只能算一次
    print(unique_data.shape)
    print(unique_data.head())

    tvc = unique_data.Types.value_counts() # 从商品类别中统计顾客购买的频次
    c = len(goodsorder.id.unique())
    print(c)
    tpd = pd.concat([tvc,tvc/c], axis=1)
    tpd.columns = ['购买频次', '购买概率']
    print('顾客购买商品类别的概率：')
    print(tpd)



    #3.分析各品类下的商品

    # # 非酒精饮料的数据分析
    # cate_data = data[data['Types']=='非酒精饮料'][['id','Goods']]
    #
    # cate_gvc = cate_data.Goods.value_counts() #从商品维度中统计顾客购买的频次
    # c = len(cate_data.id.unique()) # 非酒精饮料的总购买频次
    # print('非酒精饮料的总购买频次：%d' % c)
    # cate_gvc_pd=pd.concat([cate_gvc, cate_gvc/c], axis=1)
    # cate_gvc_pd.columns = ['购买频次', '购买概率']
    # print('顾客购买商品类别的概率:')
    # print(cate_gvc_pd)

    # 所有商品的数据分析
    # all_cates = goodtype.Types.unique()
    # for cate in all_cates:
    #     cate_data = data[data['Types'] == cate][['id', 'Goods']]
    #     cate_gvc = cate_data.Goods.value_counts()
    #     c = len(cate_data.id.unique())
    #     cate_gvc_pd = pd.concat([cate_gvc, cate_gvc/c], axis=1)
    #     print(cate+'的总购买频次：%d' % c)
    #     cate_gvc_pd.columns = ['购买频次', '购买概率']
    #     print('顾客购买商品类别的概率:')
    #     print(cate_gvc_pd)
    #     print('--------------------------------------')


    # 数据预处理
    modeldata = pd.crosstab(index=goodsorder.id,columns=goodsorder.Goods)
    print(modeldata.head())

    # 构建模型
    # 挖掘频繁项集

    print('支持度为0.2的频繁项集')
    support_20per = apriori(modeldata,min_support=0.2,use_colnames=True)
    print(support_20per)

    print('支持度为0.1的频繁项集')
    support_10per = apriori(modeldata, min_support=0.1, use_colnames=True)
    print(support_10per)

    print('支持度为0.05的频繁项集')
    support_5per = apriori(modeldata, min_support=0.05, use_colnames=True)
    print(support_5per)

    print('支持度为0.01的频繁项集')
    support_1per = apriori(modeldata, min_support=0.01, use_colnames=True)
    print(support_1per)

    # 挖掘关联规则
    print("我们选择支持度不大于0.01的频繁项集")
    print("最小置信度为0.5时")
    rules=association_rules(support_1per,metric='confidence',min_threshold=0.5)
    print(rules)
    print('----------------------')

    print("最小置信度为0.4时")
    association_rules(support_1per, metric='confidence', min_threshold=0.4)
    print(rules)
    print('-----------------------')

    print("最小置信度为0.3时")
    association_rules(support_1per, metric='confidence', min_threshold=0.3)
    print(rules)
    print('-----------------------')
```

![image-20250529132739700](图片/image-20250529132739700.png)
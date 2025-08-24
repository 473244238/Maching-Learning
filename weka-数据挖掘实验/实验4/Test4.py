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
        frequent_itemsets['support'] = frequent_itemsets['support'].round(3)
        print(f"生成 {len(frequent_itemsets)} 个频繁项集")
        print(frequent_itemsets)
        print(f"\n正在生成关联规则 (最小置信度={confidence})...")
        rules = association_rules(frequent_itemsets, metric="confidence",
                                  min_threshold=confidence)
        numeric_cols = rules.select_dtypes(include=['float64']).columns
        rules[numeric_cols] = rules[numeric_cols].round(3)
        end_time = time.time()
        print(f"\n运行时间: {(end_time - start_time) * 1000:.2f}ms")
        print(f"\n生成 {len(rules)} 条关联规则:")
        print(rules.sort_values(by=['confidence'], ascending=False))

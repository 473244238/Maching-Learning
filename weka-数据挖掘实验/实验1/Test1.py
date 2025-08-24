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
    selector = SelectKBest(score_func=mutual_info_classif, k=3)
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
        "朴素贝叶斯":GaussianNB()
    }
    # 5. 训练和评估所有模型
    results = train_and_evaluate(models, X_train, X_test, y_train, y_test)

    # 6. 打印最终比较结果
    print("\n\n" + "=" * 50)
    print("所有模型性能比较：")
    print(results[['Model', 'Runtime', 'Precision', 'Recall']])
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


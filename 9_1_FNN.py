from sklearn.datasets import load_iris
import torch
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 加载数据集
iris=load_iris()
X=iris.data         # 150个样本 4个特征
y=iris.target       # 3个类别（Setosa, Versicolor, Virginica）

# 特征标准化
scaler=StandardScaler()
X_scaled=scaler.fit_transform(X)

# 将数据集划分为训练集与测试集
X_train,X_test,y_train,y_test=train_test_split(X_scaled,y,test_size=0.2,random_state=42)

# 把数据转换成Tensor张量
X_train=torch.tensor(X_train,dtype=torch.float32)
y_train=torch.tensor(y_train,dtype=torch.long)
X_test=torch.tensor(X_test,dtype=torch.float32)
y_test=torch.tensor(y_test,dtype=torch.long)

# 创建数据集和数据加载器
train_dataset=torch.utils.data.TensorDataset(X_train,y_train)
train_loader=torch.utils.data.DataLoader(train_dataset,batch_size=32,shuffle=True)
test_dataset = torch.utils.data.TensorDataset(X_test, y_test)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32, shuffle=False)

class FNN(torch.nn.Module):
    def __init__(self,input_size,hidde_size,output_size):
        super(FNN,self).__init__()
        self.fc1=torch.nn.Linear(in_features=input_size,out_features=hidde_size)
        self.relu=torch.nn.ReLU()
        self.fc2=torch.nn.Linear(in_features=hidde_size,out_features=output_size)

    def forward(self,x):
        x=self.fc1(x)
        x=self.relu(x)
        y=self.fc2(x)
        return y



# FNN内部参数规定
input_size=4    # 输入特征数
hidde_size=16   # 隐藏层节点数
output_size=3   # 输出分类数

FNN_model=FNN(input_size,hidde_size,output_size)


# 定义损失函数与优化器
criterion=torch.nn.CrossEntropyLoss()   # 交叉熵损失函数
optimizer=torch.optim.Adam(FNN_model.parameters(),lr=0.01)  # 优化器

# 训练模型
num_epochs=100
for epoch in range(num_epochs):
    FNN_model.train()   # 设置为训练模式
    for inputs,labels in train_loader:
        # 前向传播
        outputs=FNN_model(inputs)
        # 计算损失
        loss=criterion(outputs,labels)
        # 清空梯度
        optimizer.zero_grad()
        # 反向传播
        loss.backward()
        # 更新参数
        optimizer.step()

    # 输出当前轮次训练结果
    print(f'当前轮次:{epoch+1}/{num_epochs}.损失:{loss.item():.4f}')

# 测试模型
FNN_model.eval()    # 设置模型为测试模式
y_pred=[]
y_true=[]
with torch.no_grad():   # 禁用梯度计算(不用求导)
    for inputs,labels in test_loader:
        outputs=FNN_model(inputs)
        predicted = torch.argmax(outputs, dim=1)  # 直接获取最大概率的索引
        y_pred.extend(predicted.numpy())
        y_true.extend(labels.numpy())

# 计算准确率
accuracy = accuracy_score(y_true, y_pred)
print(f'Accuracy: {accuracy * 100:.2f}%')
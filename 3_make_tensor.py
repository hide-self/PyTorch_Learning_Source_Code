import torch
import numpy as np

# 1.使用可迭代对象创建张量
tensor_list=torch.tensor([[1,2,3],[3,4,5]]) # list创建
tensor_ndarray=torch.tensor(np.array([[1,2],[1,1]]))    # ndarray创建

# 2.创建全0张量
tensor_allzero=torch.zeros(size=(2,3),dtype=float)
print(tensor_allzero)
# tensor([[0., 0., 0.],
#         [0., 0., 0.]], dtype=torch.float64)

# 3.创建全1张量
tensor_allone=torch.ones(size=(1,2,3),dtype=int)
print(tensor_allone)
# tensor([[[1, 1, 1],
#          [1, 1, 1]]])

# 4.创建服从正态分布的随机张量，形状同tensor_allone
tensor_rand=torch.randn(size=tensor_allone.size())
print(tensor_rand)
# tensor([[[ 0.4665, -1.6945, -0.5514],
#          [-1.4522, -0.0440, -0.1852]]])



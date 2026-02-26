import torch

# 1.矩阵乘法
matrix_a = torch.tensor([[1, 2], [3, 4]])
matrix_b = torch.tensor([[5, 6], [7, 8]])
matrix_product = torch.matmul(matrix_a, matrix_b)
print(matrix_product)
# tensor([[19, 22],
#         [43, 50]])

# 2.矩阵转置
matrix_c=torch.ones(size=(2,3),dtype=int)
print(matrix_c)
# tensor([[1, 1, 1],
#         [1, 1, 1]])
matrix_c_T=matrix_c.T
print(matrix_c_T)
# tensor([[1, 1],
#         [1, 1],
#         [1, 1]])
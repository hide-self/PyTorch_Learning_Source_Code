import torch

# 1.Tensor的拼接
m_a=torch.tensor([[2,2,2],[2,2,2]])
m_b=torch.tensor([[3,3,3],[3,3,3]])
m_cat1=torch.cat((m_a,m_b),dim=0)   # 沿着列往下拼接
m_cat2=torch.cat((m_a,m_b),dim=1)   # 沿着行往右拼接
print(m_cat1)
# tensor([[2, 2, 2],
#         [2, 2, 2],
#         [3, 3, 3],
#         [3, 3, 3]])
print(m_cat2)
# tensor([[2, 2, 2, 3, 3, 3],
#         [2, 2, 2, 3, 3, 3]])

# 2.Tensor的切片
m_d=torch.tensor([[1,2,3],[4,5,6]])
m_cut=m_d[1:,0:2]   # 前面的是高维度
print(m_cut)
# tensor([[4, 5]])

# 3.Tensor的升维与降维
# 3.1.unsqueeze升维
m_e=torch.tensor([[1,2,3],[4,5,6]])
m_up=m_e.unsqueeze(dim=1)   # (2,3)->(2,1,3)
print(m_up)
# tensor([[[1, 2, 3]],
#         [[4, 5, 6]]])

# 3.2.squeeze降维
m_f=torch.tensor([[1],[2],[3],[4]])
m_down=m_f.squeeze()    # (3,1)->(3,)
print(m_down)
# tensor([1, 2, 3, 4])
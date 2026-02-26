import torch

# 两个张量四则运算
tensor_a = torch.tensor([1, 2, 3])
tensor_b = torch.tensor([4, 5, 6])
# 加
sum_tensor = tensor_a + tensor_b
print(sum_tensor)       # tensor([5, 7, 9])
# 减
sub_tensor = tensor_a - tensor_b
print(sub_tensor)       # tensor([-3, -3, -3])
# 乘
product_tensor = tensor_a * tensor_b
print(product_tensor)   # tensor([4, 10, 18])
# 除
div_tensor = tensor_a / tensor_b
print(div_tensor)       # tensor([0.2500, 0.4000, 0.5000])




import torch
import numpy as np

#直接从数据
data = [[1, 2], [3, 4]]
x_data = torch.tensor(data)

print(x_data)

#从 NumPy 数组
np_array = np.array(data)
x_np = torch.from_numpy(np_array)
print(x_np)

#从另一个张量
x_ones = torch.ones_like(x_data) # retains the properties of x_data
print(f"Ones Tensor: \n {x_ones} \n")

x_rand = torch.rand_like(x_data, dtype=torch.float) # overrides the datatype of x_data
print(f"Random Tensor: \n {x_rand} \n")

#使用随机或常量值
shape = (2, 3,)
rand_tensor = torch.rand(shape)
ones_tensor = torch.ones(shape)
zeros_tensor = torch.zeros(shape)

print(f"Random Tensor: \n {rand_tensor} \n")
print(f"Ones Tensor: \n {ones_tensor} \n")
print(f"Zeros Tensor: \n {zeros_tensor}")

#张量属性
#张量属性描述了它们的形状、数据类型以及它们存储的设备。
tensor = torch.rand(3, 4)

print(f"Shape of tensor: {tensor.shape}")
print(f"Datatype of tensor: {tensor.dtype}")
print(f"Device tensor is stored on: {tensor.device}")

#张量操作
#超过 100 个张量操作，包括转置、索引、切片、数学运算、线性代数、随机抽样等
#它们都可以运行在 GPU 上（通常比在 CPU 上更快）
# We move our tensor to the GPU if available
if torch.cuda.is_available():
  tensor = tensor.to('cuda')
  print(f"Device tensor is stored on: {tensor.device}")

#标准的 NumPy 风格的索引和切片
tensor = torch.ones(4, 4)
tensor[:,1] = 0
print(tensor)

#连接张量 您可以使用 torch.cat 沿给定维度连接一系列张量
t1 = torch.cat([tensor, tensor, tensor], dim=1)
print(t1)

#相乘张量
# This computes the element-wise product
print(f"tensor.mul(tensor) \n {tensor.mul(tensor)} \n")
# Alternative syntax:
print(f"tensor * tensor \n {tensor * tensor}")

#原地操作 具有 _ 后缀的操作是原地操作。例如：x.copy_(y)、x.t_() 将会改变 x
#原地操作可以节省一些内存，但由于立即丢失历史记录，因此在计算导数时可能会出现问题。因此，不鼓励使用它们。
print(tensor, "\n")
tensor.add_(5)
print(tensor)

#与 NumPy 桥接
#CPU 上的张量和 NumPy 数组可以共享其底层的内存位置，并且更改一个会更改另一个。
#张量到 NumPy 数组
t = torch.ones(5)
print(f"t: {t}")
n = t.numpy()
print(f"n: {n}")

#张量的更改反映在 NumPy 数组中。
t.add_(1)
print(f"t: {t}")
print(f"n: {n}")

##NumPy 数组到张量
##NumPy 数组中的更改反映在张量中。
n = np.ones(5)
t = torch.from_numpy(n)
np.add(n, 1, out=n)
print(f"t: {t}")
print(f"n: {n}")













































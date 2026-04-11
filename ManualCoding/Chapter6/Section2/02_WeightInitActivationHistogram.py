import sys, os
sys.path.append("..\\..\\common")
import numpy as np
import matplotlib.pyplot as plt

from functions import *


x = np.random.randn(1000,100) # 1000个数据
node_num = 100 #各隐藏层的节点（神经元）数
hidden_layer_size = 5 # 隐藏层有5层
activations = {} #激活值的结果保存在这里

for i in range(hidden_layer_size):
    if i != 0:
        x = activations[i-1]

    #W = np.random.randn(node_num, node_num) * 1
    #W = np.random.randn(node_num, node_num) * 0.01
    W = np.random.randn(node_num, node_num) / np.sqrt(node_num)

    a = np.dot(x,W)

    print(a.shape)

    z = sigmoid(a)

    print(z.shape)

    activations[i] = z

# 绘制直方图
for i, a in activations.items():
    plt.subplot(1,len(activations), i+1)
    plt.title(str(i+1) + "-layer")
    if i !=0:
        plt.yticks([], [])

    plt.hist(a.flatten(),30,range=(0,1))

plt.show()

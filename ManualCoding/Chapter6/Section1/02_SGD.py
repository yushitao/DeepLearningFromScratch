class SGD:
    def __init__(self, lr=0.01):
        self.lr = lr

    def update(self, params, grads):
        for key in params.keys():
            params[key] -= self.lr * grads[key]



import sys, os
## sys.path.append(os.pardir)
sys.path.append("..\\..\\common\\")
sys.path.append("..\\..\\..\\Supplementary Materials")
import numpy as np
from dataset.mnist import load_mnist
## from two_layer_net import TwoLayerNet
from functions import *
from classes import *
from sample import *

#读入数据

(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=True)

network = TwoLayerNet(input_size = 784, hidden_size = 50, output_size = 10)
optimizer = SGD()

iters_num = 10000
train_size = x_train.shape[0]
batch_size = 100
learning_rate = 0.1
train_loss_list = []
train_acc_list = []
test_acc_list = []

iter_per_epoch = max(train_size/batch_size, 1)

for i in range(iters_num):
    batch_mask = np.random.choice(train_size, batch_size)
    x_batch = x_train[batch_mask]
    t_batch = t_train[batch_mask]


    #同屋误差反向传播法求梯度
    grad = network.gradient(x_batch, t_batch)

    #更新
    params = network.params
    optimizer.update(params,grad)

    loss = network.loss(x_batch, t_batch)
    train_loss_list.append(loss)

    if i%iter_per_epoch == 0:
        train_acc = network.accuracy(x_train, t_train)
        test_acc = network.accuracy(x_test, t_test)
        train_acc_list.append(train_acc)
        test_acc_list.append(test_acc)
        print("训练精度:",train_acc,"测试精度:",test_acc)



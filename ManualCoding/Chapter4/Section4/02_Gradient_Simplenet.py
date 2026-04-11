import sys,os
sys.path.append("../../")
sys.path.append("../../Chapter3/Section5")
sys.path.append("../Section2")
import numpy as np
import importlib

softmax_func = importlib.import_module("01_Softmax_Function")
CEE_func = importlib.import_module("04_CEE_Function_Batch")
NumGrad_func = importlib.import_module("01_Numerical_gradient")

class simpleNet:
    def __init__(self):
        self.W = np.random.randn(2,3) #用高斯分布进行初始化

    def predict(self,x):
        return np.dot(x,self.W)

    def loss(self,x,t):
        z = self.predict(x)
        y = softmax_func.softmax(z)
        loss = CEE_func.cross_entropy_error_batch(y,t)
        return loss


if __name__ == "__main__":
    net = simpleNet()
    print("权重参数：",net.W) #权重参数

    x = np.array([0.6,0.9])
    p = net.predict(x)
    print("预测值：",p)

    idmax = np.argmax(p) #最大值索
    print("最大值索引：", idmax)

    t = np.array([0,0,1]) #正确解标签
    ls = net.loss(x,t)
    print("损失值：",ls)

    def f(W):
        return net.loss(x,t)

    dW = NumGrad_func.numerical_gradient(f,net.W)
    print(dW)


    # 使用lambda表达式
    f = lambda W:net.loss(x,t)
    dW = NumGrad_func.numerical_gradient(f,net.W)

    print(dW)



import sys,os
sys.path.append("../../")
sys.path.append("../Section2/")
sys.path.append("../Section5/")
import importlib
import numpy as np
import pickle
from dataset.mnist import load_mnist

step_func = importlib.import_module("03_Step_Function")
sigmoid_func = importlib.import_module("04_Sigmoid_Function")
softmax_func = importlib.import_module("01_Softmax_Function")

def get_data():
    (x_train,t_train),(x_test,t_test) = load_mnist(normalize = True, flatten = True, one_hot_label = False)
    return x_test,t_test

def init_network():
    with open("sample_weight.pkl",'rb') as f:
        network = pickle.load(f)
    return network

def predict(network, x):
    W1,W2,W3 = network['W1'],network['W2'],network['W3']
    b1,b2,b3 = network['b1'],network['b2'],network['b3']
    a1 = np.dot(x,W1) + b1
    z1 = sigmoid_func.sigmoid(a1)

    a2 = np.dot(z1,W2) + b2
    z2 = sigmoid_func.sigmoid(a2)

    a3 = np.dot(z2,W3) + b3
    y  = softmax_func.softmax(a3)

    return y

x,t = get_data()
network = init_network()

batch_size = 100 #批数量

accuracy_cnt = 0
for i in range(0,len(x),batch_size):
    x_batch = x[i:i+batch_size]
    y_batch = predict(network,x_batch)
    p = np.argmax(y_batch,axis=1) #获取概率最高的元素的索引
    accuracy_cnt += np.sum(p == t[i:i+batch_size])

print("Accuracy:" + str(float(accuracy_cnt)/len(x)))

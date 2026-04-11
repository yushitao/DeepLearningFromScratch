import numpy as np


def step(x):
    return np.array(x > 0, dtype = int)


def sigmoid(x):
    return 1/(1 + np.exp(-x))

def ReLU(x):
    return np.maximum(0, x)

def tanh(x):
    return np.tanh(x)

def identity(x):
    return x


def softmax(a):
    if a.ndim == 1:
        x = a.reshape(1, a.size)
    else:
        x = a.copy()

    x = x.T
    x = x - np.max(x, axis=0) #溢出对策
    y = np.exp(x) / np.sum(np.exp(x), axis=0)

    return y.T


def mean_squared_error(y,t):
    return 0.5 * np.sum((y - t) ** 2)


def cross_entropy_error(y,t):
    if y.ndim == 1:
        t = t.reshape(1,t.size)
        y = y.reshape(1,y.size)

    # 监督数据是one-hot-vector的情况下，转换为正确解标签的索引
    if t.size == y.size:
        t = t.argmax(axis=1)

    batch_size = y.shape[0]

    return -np.sum(np.log(y[np.arange(batch_size), t] + 1e-7)) / batch_size



def numerical_diff(f,x):
    h = 1e-4 #0.0001
    return (f(x+h) - f(x-h))/(2*h)


def numerical_gradient(f,x):
    h = 1e-4 #0.0001
    grad = np.zeros_like(x) #生成和x形状相同的数组

    it = np.nditer(x,flags=['multi_index'],op_flags=['readwrite'])
    
    while not it.finished:
        idx = it.multi_index
        tmp_val = x[idx]
        # f(x+h)的计算
        x[idx] = float(tmp_val) + h
        fxh1 = f(x)

        # f(x-h)的计算
        x[idx] = float(tmp_val) - h
        fxh2 = f(x)

        grad[idx] = (fxh1 - fxh2) / (2*h)
        x[idx] = tmp_val #还原值
        it.iternext()
    return grad


def smooth_curve(x):
    ### 用于使损失函数的图形变圆滑

    window_len = 11
    s = np.r_[x[window_len-1:0:-1], x, x[-1:-window_len:-1]]
    w = np.kaiser(window_len, 2)
    y = np.convolve(w/w.sum(), s, mode='valid')
    return y[5:len(y)-5]


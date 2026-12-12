import torch
import matplotlib.pyplot as plt


X = torch.tensor([25, 30, 35, 40, 45, 50,
              55, 60, 65, 70, 75, 80]) # размер квартиры (м^2)

y = torch.tensor([2.8, 3.1, 3.9, 4.2, 4.8, 5.0,
              5.7, 6.4, 6.7, 7.3, 7.6, 8.4]) # стоимость квартиры (млн)

w=torch.zeros(1, requires_grad=True)
b=torch.tensor(0.0, requires_grad=True)

S=X*w+b

def los(MSE=0):
    for i in range(len(S)):
        MSE=MSE+ ((y[i]-S[i])**2)/len(S)
    return MSE
MSE=los()


def grad(new_w, new_b):
    MSE.backward()
    new_w=






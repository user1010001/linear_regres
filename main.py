import torch
import matplotlib.pyplot as plt


X = torch.tensor([25, 30, 35, 40, 45, 50,
              55, 60, 65, 70, 75, 80]) # размер квартиры (м^2)

y = torch.tensor([2.8, 3.1, 3.9, 4.2, 4.8, 5.0,
              5.7, 6.4, 6.7, 7.3, 7.6, 8.4]) # стоимость квартиры (млн)

w=torch.zeros(1, requires_grad=True)
b=torch.tensor(0.0, requires_grad=True)



def los():
    MSE=0
    S = X * w + b
    for i in range(len(S)):
        MSE= MSE+ ((y[i]-S[i])**2)/len(S)
    return MSE





def grad(w,b):
    k=0
    while los()>0.05:
        k+=1
        los().backward()
        with torch.no_grad():
            w-= 0.0001* w.grad
            b-= 0.0001* b.grad
        w.grad.zero_()
        b.grad.zero_()
    return w,b,k

k=grad(w,b)[2]
print(los(), k)

S = X * w + b
plt.scatter(X, y, label="Реальные данные")
plt.plot(X, S.detach(), color="red", label="Линейная регрессия")

plt.xlabel("Площадь квартиры")
plt.ylabel("Стоимость квартиры")
plt.legend()
plt.grid()
plt.show()







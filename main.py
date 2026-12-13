import torch
import matplotlib.pyplot as plt


X = torch.tensor([25, 30, 35, 40, 45, 50,
              55, 60, 65, 70, 75, 80]) # размер квартиры (м^2)

y = torch.tensor([2.8, 3.1, 3.9, 4.2, 4.8, 5.0,
              5.7, 6.4, 6.7, 7.3, 7.6, 8.4]) # стоимость квартиры (млн)

w=torch.zeros(1, requires_grad=True)
b=torch.tensor(0.0, requires_grad=True)



def los(X,y, w,b):
    S = X * w + b
    MSE=torch.mean((y-S)**2)
    return MSE





def grad(w,b, lr=0.0001):
    k=0
    loss=los(X,y, w,b)
    while loss>0.05:
        k+=1
        loss.backward()
        with torch.no_grad():
            w-= lr* w.grad
            b-= lr* b.grad
        b.grad.zero_()
        w.grad.zero_()
        loss = los(X, y, w, b)
    return w,b,k

k=grad(w,b)[2]
print(los(X,y, w,b), k)

S = X * w + b
plt.scatter(X, y, label="Реальные данные")
plt.plot(X, S.detach(), color="red", label="Линейная регрессия")

plt.xlabel("Площадь квартиры")
plt.ylabel("Стоимость квартиры")
plt.legend()
plt.grid()
plt.show()







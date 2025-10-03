import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(0, 10, 1000)
a_values = [8/20000, 60/100, 60/600, 278/600]
b_values = [9/20000, 55/100, 55/600, 250/600]
k_values = [1/np.sqrt(8*9), 1/(np.sqrt(2/(1/8+1/9))), 1/(np.sqrt(2/(1/60+1/55))), 1/(np.sqrt(2/(1/278+1/250)))]

plt.figure(figsize=(10, 6))

y = 1 / np.exp((1 - a_values[0] * b_values[0]) * k_values[1] * x)
plt.plot(x, y, label=f'a={a_values[0]}, b={b_values[0]}, k={k_values[1]}')
y = 1 / np.exp(x*k_values[0])
plt.plot(x, y, label=f'a={a_values[0]}, b={b_values[0]}, k={k_values[0]}')


#for a, b, k in zip(a_values, b_values, k_values):
 #   y = 1 / np.exp((1 - a * b) * k * x)
  #  plt.plot(x, y, label=f'a={a}, b={b}, k={k}')
   # y = 1 / np.exp(x*k)

plt.title('Графики функции 1/e^((1-a*b)*k*x)')
plt.xlabel('Кол-во встреч')
plt.ylabel('Расстояние')
plt.legend()
plt.grid()
plt.show()

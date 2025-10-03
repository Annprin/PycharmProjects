import numpy as np
import matplotlib.pyplot as plt

# Параметры сигнала
alpha = 2.0 * np.pi  # Замените это на ваше значение
# omega = 2.0 * np.pi  # Замените это на ваше значение
phi = 0  # Замените это на ваше значение
t1 = 0
t2 = 2 * np.pi
omega = 2*np.pi/(t2-t1)  # Замените это на ваше значение

# Создание массива частот (Ω - ω)
frequencies = np.linspace(-5, 5, 1000)

# Рассчитываем спектр
spectrum_real = ((-alpha / (4 * np.pi)) * (
    (np.exp(1j * ((omega - frequencies) * t2 + phi)) - np.exp(1j * ((omega - frequencies) * t1 + phi))) / (omega - frequencies) +
    (np.exp(-1j * ((frequencies + omega) * t2 + phi)) - np.exp(-1j * ((frequencies + omega) * t1 + phi))) / (frequencies + omega)
)).real

spectrum_imag = ((-alpha / (4 * np.pi)) * (
    (np.exp(1j * ((omega - frequencies) * t2 + phi)) - np.exp(1j * ((omega - frequencies) * t1 + phi))) / (omega - frequencies) +
    (np.exp(-1j * ((frequencies + omega) * t2 + phi)) - np.exp(-1j * ((frequencies + omega) * t1 + phi))) / (frequencies + omega)
)).imag

# Построение графика действительной части спектра
plt.figure(figsize=(10, 6))
plt.grid
plt.subplot(2, 1, 1)
plt.plot(frequencies, spectrum_real)
plt.title('Действительная часть спектра')
plt.xlabel('Частота (Ω - ω)')
plt.ylabel('Амплитуда')

# Построение графика мнимой части спектра
plt.subplot(2, 1, 2)
plt.plot(frequencies, spectrum_imag)
plt.title('Мнимая часть спектра')
plt.xlabel('Частота (Ω - ω)')
plt.ylabel('Амплитуда')

plt.tight_layout()
plt.show()
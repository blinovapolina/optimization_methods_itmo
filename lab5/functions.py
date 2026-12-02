"""Тестовая функция и эталон, используемый только для анализа результатов"""
import numpy as np

BOUNDS = [(-10.0, 10.0), (-10.0, 10.0)]
REFERENCE_X = np.array([8.055023475736563, 9.664590019241272])
REFERENCE_F = -19.208502567886732
SUCCESS_THRESHOLD = 1e-4


def holder(x):
    x1, x2 = x
    radius = np.hypot(x1, x2)
    return -np.abs(np.sin(x1) * np.cos(x2) * np.exp(np.abs(1 - radius / np.pi)))

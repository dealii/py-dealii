from math import fsum


def mean_square(values):
    return fsum(value**2 for value in values) / len(values)

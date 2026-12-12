"""Numerisk verifisering av RFS-utledningen (arXiv:2612.00568):
round(x) rotert 45 grader -> trekantbølge -> 1. Fourier-ledd -> surrogat-gradient.
"""
import numpy as np

SQ2 = np.sqrt(2.0)

# 1) Trappefunksjonen (x, round(x)), samplet tett
x = np.linspace(-3, 3, 600_001)
xq = np.round(x)

# 2) Roter 45 grader: t langs diagonalen y=x, f vinkelrett på den
t = (x + xq) / SQ2
f = (xq - x) / SQ2

# Paperets lukkede form for trekantbølgen, periode T = sqrt(2)
T = SQ2
frac = lambda z: z - np.floor(z)
f_closed = (1 / (2 * SQ2)) * (1 - 4 * np.abs(frac((t - T / 4) / T) - 0.5))
print(f"maks |f_rotert - trekant_lukket| = {np.max(np.abs(f - f_closed)):.2e}")
print(f"periode T = {T:.4f}, amplitude = {f.max():.4f} (forventet 1/(2*sqrt2) = {1/(2*SQ2):.4f})")

# 3) Fourier: f(t) = -A * sum (-1)^m/(2m+1)^2 sin((2m+1) sqrt2 pi t), A = 2sqrt2/pi^2
tt = np.linspace(0, T, 200_001)[:-1]
ff = (1 / (2 * SQ2)) * (1 - 4 * np.abs(frac((tt - T / 4) / T) - 0.5))
b1 = 2 / T * np.mean(ff * np.sin(SQ2 * np.pi * tt)) * T  # sin-koeffisient for grunntonen
print(f"1. Fourier-koeff = {b1:.5f}  ->  A = {-b1:.5f}  (2*sqrt2/pi^2 = {2*SQ2/np.pi**2:.5f})")
f0 = -(2 * SQ2 / np.pi**2) * np.sin(SQ2 * np.pi * tt)
print(f"rel. L2-feil ved kun 1. ledd (M=0): {np.linalg.norm(ff-f0)/np.linalg.norm(ff):.3%}")

# 4) Surrogat-gradient: implisitt kurve x_q - x = -sqrt2*A*sin(pi(x+x_q)).
#    Sjekk analytisk dxq/dx = (1-k)/(1+k), k = sqrt2*pi*A*cos(pi(x+xq)), mot numerisk løsning.
A = 0.184
c = SQ2 * np.pi * A

def solve_xq(x0, guess):
    y = guess
    for _ in range(100):  # Newton på F(y) = y - x0 + sqrt2*A*sin(pi(x0+y))
        F = y - x0 + SQ2 * A * np.sin(np.pi * (x0 + y))
        dF = 1 + c * np.cos(np.pi * (x0 + y))
        y = y - F / dF
    return y

xs = np.linspace(-0.45, 0.45, 19)
h = 1e-6
num = (solve_xq(xs + h, np.round(xs)) - solve_xq(xs - h, np.round(xs))) / (2 * h)
ys = solve_xq(xs, np.round(xs))
ana = (1 - c * np.cos(np.pi * (xs + ys))) / (1 + c * np.cos(np.pi * (xs + ys)))
print(f"maks |numerisk - analytisk dxq/dx| på glatt kurve = {np.max(np.abs(num-ana)):.2e}")

# 5) Konditionering: kappa = max g / min g, g(theta) = (1-c cos(pi theta))/(1+c cos(pi theta))
for kappa in (10, 100):
    Ak = (kappa - 1) / ((kappa + 1) * SQ2 * np.pi)
    print(f"kappa={kappa:>3} -> A = {Ak:.4f}")
th = np.linspace(-0.5, 0.5, 10001)
g = (1 - c * np.cos(np.pi * th)) / (1 + c * np.cos(np.pi * th))
print(f"A=0.184: g(0)={g[5000]:.3f} (på gitterpunkt), g(+-0.5)={g[0]:.3f} (ved beslutningsgrense), "
      f"kappa={g.max()/g.min():.2f}, snitt g={g.mean():.3f}")

from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
data = pd.read_csv(root / 'normalization_comparison.csv')
base = data.query('b == 1').sort_values('Ra')
ra = base.Ra.to_numpy()
b = np.sort(data.b.unique())
assert np.array_equal(b, [1, 2, 4, 8, 16, 32])
assert len(ra) == 228 and np.all(np.diff(ra) > 0)

def matrix(name):
    values = data.pivot(index='Ra', columns='b', values=name).loc[ra, b].to_numpy()
    assert np.isfinite(values).all()
    return values

first, second, rank = map(matrix, ('W1', 'W2', 'K90'))
higher = 1 - first - second
np.testing.assert_allclose(higher, matrix('higher'), atol=1e-14)

steps = np.diff(second, axis=1)
flip = np.r_[False, (steps[:-1] < 0).all(1) & (steps[1:] > 0).all(1)]
lead = (second > higher).all(1)
assert flip.sum() == 3 and ra[flip & lead].tolist() == [2250000]
print('Second-weight reversal, then subset with dominance:', ra[flip], ra[flip & lead])
low = first.argmin(1)
high = higher.argmax(1)
strong = (low == high) & (low > 0) & (low < len(b)-1)
assert strong.sum() == 23 and ra[strong][0] == 620000000
assert np.all(b[low[strong]] == 4)
assert (rank[strong,-1].min(), rank[strong,-1].max(), rank[~strong,-1].max()) == (9,20,7)

left = np.flatnonzero(strong[:-1] != strong[1:])
right = left + 1
s = np.where(strong[left],left,right)
other = np.where(strong[left],right,left)
assert len(left) == 15 and (s == left).sum() == 7
A = base.A.to_numpy()
delta = base.delta_T_over_H.to_numpy()
assert np.all(A[s] > A[other]) and np.all(delta[s] < delta[other])
print('Joint extrema:', ra[strong])
print('Ra with joint extrema, adjacent Ra, speed ratio, near-wall length ratio')
for i,j in zip(s,other):
    print(ra[i],ra[j],A[i]/A[j],delta[i]/delta[j])


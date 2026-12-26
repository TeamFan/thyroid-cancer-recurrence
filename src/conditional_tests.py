"""Conditional Pearson tests with exact integer weights and a Holm adjustment."""
from bisect import bisect_left
from collections import defaultdict
from itertools import accumulate
from math import comb, erfc, lcm, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def contributions(sizes, total, scale):
    """Weights indexed by partial event count and scaled sum of x_i^2 / n_i."""
    table = defaultdict(dict)
    terms = [[(k, k*k*(scale//n), comb(n,k)) for k in range(min(total,n)+1)]
             for n in sizes]

    def add(i, count, score, mass):
        if i == len(terms):
            row = table[count]
            row[score] = row.get(score,0) + mass
            return
        for k,v,c in terms[i]:
            if count+k > total:
                break
            add(i+1, count+k, score+v, mass*c)

    add(0,0,0,1)
    return table


def conditional(counts, events):
    """Upper tail of the Pearson statistic given both margins, including ties."""
    n = list(map(int,counts))
    a = list(map(int,events))
    if len(n)!=len(a) or any(m<=0 or not 0<=k<=m for m,k in zip(n,a)):
        raise ValueError("invalid table")
    total = sum(a)
    scale = lcm(*n)
    observed = sum(k*k*(scale//m) for k,m in zip(a,n))
    # Balance the numbers of configurations in two independent enumerations.
    halves = [[],[]]
    sizes = [1,1]
    for m in sorted(n, reverse=True):
        i = int(sizes[0]>sizes[1])
        halves[i].append(m)
        sizes[i] *= min(total,m)+1
    left, right = (contributions(h,total,scale) for h in halves)
    mass = tail = 0
    for count, terms in left.items():
        other = right.get(total-count)
        if not other:
            continue
        keys = sorted(other)
        suffix = list(accumulate(other[k] for k in reversed(keys)))[::-1]+[0]
        mass += suffix[0]*sum(terms.values())
        tail += sum(w*suffix[bisect_left(keys,observed-x)] for x,w in terms.items())
    if mass!=comb(sum(n),total):
        raise ArithmeticError("conditional weights do not sum to one")
    return tail/mass


def age_test(age, label):
    """Two-sided Mann–Whitney test with ties and a continuity correction."""
    n = len(age)
    r = int(label.sum())
    u = age.rank()[label].sum()-r*(r+1)/2
    t = age.value_counts().to_numpy()
    var = r*(n-r)/12*((n+1)-sum(t**3-t)/(n*(n-1)))
    return erfc(max(0,abs(u-r*(n-r)/2)-.5)/sqrt(2*var))


def holm(p):
    p = np.array(p,float)
    idx = np.argsort(p)
    adj = np.minimum(1,np.maximum.accumulate(p[idx]*np.arange(len(p),0,-1)))
    return adj[np.argsort(idx)]


def analyse(data):
    p = {}
    label = data.Recurred.eq("Yes")
    for name in data.columns.drop(["Age","Recurred"]):
        table = pd.crosstab(data[name],label)
        p[name] = conditional(table.sum(axis=1),table[True])
    p["Age"] = age_test(data.Age,label)
    result = pd.DataFrame({"variable":list(p),"p":list(p.values())})
    result["holm"] = holm(result.p)
    return result.sort_values("p")


if __name__=="__main__":
    out = analyse(pd.read_csv(ROOT/"data/Thyroid_Diff.csv"))
    out.to_csv(ROOT/"results/tables/conditional.csv",index=False)

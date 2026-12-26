"""Nested evaluation with identical non-response profiles kept together."""
from pathlib import Path
import numpy as np
import pandas as pd

from ablation import auc_kernel, tuned_scores

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = np.array([.5,1.,2.,4.,8.,16.,32.,64.,np.inf])


def profiles(data):
    # The smaller of the two logistic feature sets determines group membership.
    features = data.columns.drop(["Recurred","Response"]).tolist()
    return data.groupby(features,sort=True).ngroup()


def folds(data,seed):
    group = profiles(data)
    labels = np.random.default_rng(seed).permutation(group.nunique())%5
    return pd.Series(labels[group.to_numpy()],index=data.index)


def rates(train,test):
    """Response-specific score and risk-stratified shrinkage scores."""
    y = train.Recurred.eq("Yes").astype(float)
    pooled = test.Response.map(y.groupby(train.Response).mean()).fillna(y.mean()).to_numpy()
    index = pd.MultiIndex.from_frame(test[["Response","Risk"]])
    counts = y.groupby([train.Response,train.Risk]).agg(["sum","size"]).reindex(index,fill_value=0)
    totals = counts["size"].to_numpy()[:,None]
    events = counts["sum"].to_numpy()[:,None]
    pred = pooled[:,None]+(events-totals*pooled[:,None])/(totals+WEIGHTS)
    return pred


def choose_weight(train,inner):
    losses = np.zeros(len(WEIGHTS))
    for k in range(5):
        pred = rates(train.loc[inner!=k],train.loc[inner==k])
        y = train.loc[inner==k].Recurred.eq("Yes").to_numpy()
        losses += ((pred-y[:,None])**2).sum(axis=0)
    return np.argmin(losses)


def estimate(train,test,inner):
    opt = choose_weight(train,inner)
    pred = rates(train,test)
    yield "Response",pred[:,-1],np.nan
    yield "ResponseRisk",pred[:,opt],WEIGHTS[opt]
    for name,fields in (("Ridge16",[]),("Ridge15",["Response"])):
        p,info = tuned_scores(train.drop(columns=fields),test.drop(columns=fields),inner)
        yield name,p,info["penalty"]


def assess(data,train,test,reps=10):
    x = data.loc[train].sort_index()
    rows = []
    def evaluate(fit,hold,r,k):
        label = hold.Recurred.eq("Yes").to_numpy()
        inner = folds(fit,[264,r,k])
        for model,p,chosen in estimate(fit,hold,inner):
            a = auc_kernel(p,label)
            rows.append(dict(repetition=r,fold=k,model=model,parameter=chosen,n=len(hold),
                             events=label.sum(),pairs=a.size,credit=a.sum(),auc=a.mean(),
                             brier=((p-label)**2).mean()))
    for r in range(1,reps+1):
        outer = folds(x,[186,r])
        for k in range(5):
            evaluate(x.loc[outer!=k],x.loc[outer==k],r,k)
    evaluate(x,data.loc[test],0,0)
    return pd.DataFrame(rows)


if __name__=="__main__":
    from common import features_and_target,load_data,split
    data = load_data()
    a,b,_,_ = split(*features_and_target(data))
    assess(data,a.index,b.index).to_csv(ROOT/"results/tables/profiles.csv",index=False)

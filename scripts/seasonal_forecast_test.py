"""Do seasonal climate forecasts improve the drought and harvest forecasts?

ECMWF SEAS5 (Copernicus Climate Data Store, seasonal-monthly-single-levels, ensemble mean of the
hindcasts and forecasts, system 51 for 2002-2016 and system 5 for 2017-2020). For each forecast
month and 1-degree cell (given to every 0.25-degree cell inside it): rainfall summed over the next three and the next five months (lead months
2-4 and 2-6, i.e. the months after the issue month) and mean 2 m temperature over the next three,
each as a standardised anomaly against 2002-2015 for the same start month
(data/seas5_outlook_2002_2020.parquet).

Monthly forecasts: the operational inputs with and without the outlook, trained on 2002-2015,
compared on the validation years 2016-2018, then scored on 2019-2020. Harvest model: the outlook
averaged over each country's cropland added to the ridge regression, each year left out in turn.
Writes outputs/tables/seasonal_forecast_test.txt.
"""
import sys; sys.path[:0]=["src","scripts"]
import numpy as np, pandas as pd, insights as I, run_forecasts as R, improvements as M
from mena_ew import features as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import RidgeCV
from sklearn.metrics import brier_score_loss, roc_auc_score
s5=R.seas5()
d,cells,_=I.prepare()
d=d.merge(s5,on=["cell_id","year","month"],how="left")
base=F.BASE+F.MEMORY+F.STORAGE; S5=["s5_rain3","s5_rain6","s5_temp3"]
tr,va,te=d.year.between(2002,2015),d.year.between(2016,2018),d.year.between(2019,2020)
mk=lambda: HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,max_leaf_nodes=31,l2_regularization=1.0,random_state=0)
LOG=[]
_print=print
def print(*a,**k):
    LOG.append(" ".join(str(x) for x in a)); _print(*a,**k)
print("== monthly forecast (Brier skill vs 2002-2015 climatology)")
for h in R.LEADS:
    y=I.target(d,h); m=y.notna()
    tm=((d.month-1+h)%12)+1
    clim=pd.DataFrame({"c":d.cell_id,"tm":tm,"y":y})[tr&m].groupby(["c","tm"]).y.mean()
    cl=pd.Series(pd.MultiIndex.from_arrays([d.cell_id,tm]).map(clim),index=d.index).fillna(y[tr&m].mean())
    out={}
    for name,cols in (("current",base),("+ SEAS5",base+S5)):
        p=mk().fit(d.loc[tr&m,cols],y[tr&m]).predict_proba(d.loc[va&m,cols])[:,1]
        v=1-brier_score_loss(y[va&m],p)/brier_score_loss(y[va&m],cl[va&m])
        p2=mk().fit(d.loc[(tr|va)&m,cols],y[(tr|va)&m]).predict_proba(d.loc[te&m,cols])[:,1]
        t=1-brier_score_loss(y[te&m],p2)/brier_score_loss(y[te&m],cl[te&m])
        out[name]=(round(v,3),round(t,3),round(roc_auc_score(y[te&m],p2),3))
    print(h,"months  validation/test BSS, test AUC:",out,flush=True)
# harvest model, Jan-Apr, production, LOYO
print("== harvest model (production losses, AUC, each year left out, harvests 2002-2020)")
fr=M.harvest_season_frames(d, cells)
crop=cells[cells.crop_frac>=0.05].set_index("cell_id"); w=crop.crop_frac
L=M.harvest_series(); Lp=L[L.target=="production"]; Lp=Lp[Lp.year<=2020]
cols0=M.HARVEST_INPUTS["water + greenness"]
for mon,mo in M.ISSUE.items():
    q=s5[(s5.month==mo)&s5.cell_id.isin(crop.index)].copy(); q["w"]=q.cell_id.map(w); q["country"]=q.cell_id.map(crop.country)
    q=q.dropna(subset=["s5_rain3"])
    agg=q.groupby(["country","year"]).apply(lambda g: pd.Series({"s5_rain3":np.average(g.s5_rain3,weights=g.w),"s5_temp3":np.average(g.s5_temp3.fillna(0),weights=g.w)})).reset_index()
    X=M.harvest_frame(Lp,fr[mon].merge(agg,on=["country","year"],how="left"))
    res={}
    for name,cols in (("current",cols0),("+ SEAS5 rain",cols0+["s5_rain3"]),("+ SEAS5 rain+temp",cols0+["s5_rain3","s5_temp3"]),("SEAS5 alone",["s5_rain3","s5_temp3"])):
        sc=pd.Series(np.nan,index=X.index); lab=pd.Series(np.nan,index=X.index)
        for yr in np.sort(X.year.unique()):
            trm,tem=X.year!=yr,X.year==yr
            lb=M.fold_labels(Lp,X,yr); Z=M._within_country(X,trm,cols)
            sc[tem]=-RidgeCV(alphas=np.logspace(-1,3,20)).fit(Z[trm],lb.anom[trm]).predict(Z[tem]); lab[tem]=lb.loss[tem].astype(float)
        res[name]=round(roc_auc_score(lab,sc),3)
    print(mon,len(X),int(lab.sum()),res,flush=True)

open(R.TAB / "seasonal_forecast_test.txt","w").write("\n".join(LOG)+"\n")

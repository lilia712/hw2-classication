from pathlib import Path
import sys, json, shutil, tempfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
import joblib

root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(root/'src'))
from classification.data import BinaryDataset, load_column_types, resolve_columns, make_split, write_split_rows
from classification.features import aggregate_loginfo, aggregate_userupdate, build_preprocessor

source = root/'dataset_risk'
out = root/'outputs'/'data'
out.mkdir(parents=True, exist_ok=True)
temp = tempfile.TemporaryDirectory()
stage = Path(temp.name)

def read(name):
    return pd.read_csv(source/name, encoding='gbk', low_memory=False)

def assemble(suffix):
    m = read(f'Master_{suffix}_Set.csv')
    result = m.set_index('Idx')
    counts = {}
    for prefix, date, fn in [('LogInfo', 'LogInfo3', aggregate_loginfo), ('Userupdate_Info', 'UserupdateInfo2', aggregate_userupdate)]:
        ev = read(f'{prefix}_{suffix}_Set.csv').rename(columns={'Listinginfo1':'ListingInfo1'})
        moment = pd.to_datetime(ev[date], errors='coerce', format='mixed')
        listing = pd.to_datetime(ev['ListingInfo1'], errors='coerce', format='mixed')
        valid = moment.notna() & listing.notna() & (moment < listing)
        counts[prefix] = {'rows':len(ev), 'excluded_same_or_after_or_invalid':int((~valid).sum())}
        ag = fn(ev.loc[valid].copy())
        result = result.join(ag, how='left')
    for c in ['log_events','log_codes','log_categories','log_days','log_n_7d','log_n_30d','log_n_90d','log_n_180d','log_n_365d','uu_events','uu_fields','uu_days','uu_n_7d','uu_n_30d']:
        result[c] = result[c].fillna(0)
    return result.reset_index(), counts

train, counts = assemble('Training')
hold, counts_hold = assemble('Test')
idx=np.arange(len(train))
dataset=BinaryDataset(train.drop(columns=['Idx','target']).reset_index(drop=True), train.target.to_numpy(), train.Idx.to_numpy())
split=make_split(dataset,seed=42)
itr,iv,it=split.train,split.validation,split.test
parts={'train':itr,'validation':iv,'test':it}
stats=[]
for c in train.columns:
    s=train[c]; n=pd.to_numeric(s,errors='coerce') if pd.api.types.is_numeric_dtype(s) else None
    row={'column':c,'dtype':str(s.dtype),'missing_count':int(s.isna().sum()),'missing_rate':s.isna().mean(),'unique':s.nunique()}
    if n is not None:
        row.update({'mean':n.mean(),'std':n.std(),'min':n.min(),'p25':n.quantile(.25),'median':n.median(),'p75':n.quantile(.75),'max':n.max()})
    stats.append(row)
pd.DataFrame(stats).to_csv(stage/'feature_statistics.csv',index=False,encoding='utf-8-sig',lineterminator='\n')
write_split_rows(split).to_csv(stage/'split.csv',index=False,encoding='utf-8',lineterminator='\n')
drop=['WeblogInfo_1','WeblogInfo_3']
x=train.drop(columns=['Idx','target','ListingInfo']+drop)
h=hold.drop(columns=['Idx','ListingInfo']+drop)
roles=resolve_columns(x,load_column_types(source/'var_info.csv'))
num=list(roles.numerical); cat=list(roles.categorical)
for c in cat:
    x[c]=x[c].astype('string').fillna('__MISSING__').astype(str)
    h[c]=h[c].astype('string').fillna('__MISSING__').astype(str)
prep=build_preprocessor(roles,scale=False,min_frequency=50)
prep.fit(x.iloc[itr])
names=prep.get_feature_names_out()
assert len(names)==len(set(names))
def export(label, frame, ids, y=None):
    mat=prep.transform(frame)
    path=stage/(label+'.csv')
    for start in range(0,len(frame),500):
        z=mat[start:start+500]
        if hasattr(z,'toarray'): z=z.toarray()
        df=pd.DataFrame(z,columns=names)
        df.insert(0,'Idx',ids.iloc[start:start+500].to_numpy())
        if y is not None: df.insert(1,'target',y.iloc[start:start+500].to_numpy())
        df.to_csv(path,index=False,mode='w' if start==0 else 'a',header=start==0,encoding='utf-8',float_format='%.7g',lineterminator='\n')
for name, ix in parts.items(): export('processed_'+name,x.iloc[ix],train.Idx.iloc[ix],train.target.iloc[ix])
export('processed_unlabelled',h,hold.Idx)
joblib.dump(prep,stage/'preprocessor.joblib')
fig,ax=plt.subplots(figsize=(5,4)); vc=train.target.value_counts().sort_index(); ax.bar(['Normal (0)','Default (1)'],vc.values,color=['#4c78a8','#e45756']); ax.set_ylabel('Loans'); ax.set_title('Target distribution');
for i,v in enumerate(vc): ax.text(i,v,str(v),ha='center',va='bottom')
fig.tight_layout(); fig.savefig(stage/'class_balance.png',dpi=150); plt.close(fig)
miss=train.drop(columns=['Idx','target']).isna().mean().sort_values(ascending=False).head(20).sort_values(); fig,ax=plt.subplots(figsize=(8,6)); ax.barh(miss.index,miss.values,color='#4c78a8'); ax.set_xlabel('Missing proportion'); ax.set_title('Top 20 missing features'); fig.tight_layout(); fig.savefig(stage/'missing_rate.png',dpi=150); plt.close(fig)
meta={'split_seed':42,'split_sizes':{k:len(v) for k,v in parts.items()},'positive_counts':{k:int(train.target.iloc[v].sum()) for k,v in parts.items()},'excluded_event_rows':{'training':counts,'unlabelled':counts_hold},'dropped_high_missing':drop,'feature_count':len(names),'numerical_count':len(num),'categorical_count':len(cat),'scaling':'not applied; fit within model pipeline on training fold','sampling':'not applied; consider class_weight during model training','same_day_policy':'excluded','preprocessor_fit':'training split only'}
(stage/'preprocessing_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
assert len(set(train.Idx.iloc[itr]) & set(train.Idx.iloc[iv]))==0
assert not np.isnan(prep.transform(x.iloc[itr[:100]]).data).any()
for p in stage.iterdir(): shutil.copy2(p,out/p.name)
print(json.dumps(meta,ensure_ascii=False,indent=2))

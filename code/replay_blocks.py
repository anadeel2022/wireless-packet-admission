"""Offline replay of field.py from the bundled sufficient statistics."""
from model import OUT,table
import pandas as pd
import numpy as np
inputs=pd.read_csv(OUT/'field_inputs.csv')
rows=[]
for x in inputs.itertuples():
    for method in ('CP','MLE','prefix','prefix42','three'):
        if method=='three':
            k=3
        elif method in ('CP','MLE'):
            k=int(table(128,.025,method,.9,.05,3)[1][x.train1])
        else:
            n,name=(128,'train') if method=='prefix' else (42,'last')
            k=next((u for u in (1,2,3) if table(n,.025,'CP',.9,.05,1)[1][getattr(x,name+str(u))]),0)
        y=getattr(x,'test'+str(k)) if k else 0
        a=128 if k else 0
        rows.append([x.node,x.mod,x.fill,x.block,method,x.train1,x.train2,x.train3,k,128,a,y,a-y,128*k,128-x.test1,128-x.test2,128-x.test3])
old=pd.read_csv(OUT/'field_blocks.csv')
df=pd.DataFrame(rows,columns=old.columns)
pd.testing.assert_frame_equal(df,old,check_dtype=False)
print(df.groupby(['fill','method'])[['offered','eligible','delivered','exhausted','reserved']].sum())
df.to_csv(OUT/'field_blocks.csv',index=False)
z=df.groupby(['fill','method','mod']).sum(numeric_only=True)
z['delivery']=z.delivered/z.offered
z['loss']=z.exhausted/z.eligible
z['commitment']=z.reserved/z.eligible
z.to_csv(OUT/'field_summary.csv')
from field import mix
mix()

"""ML-проба: HistGB на 16 признаках, purged walk-forward (discovery→val→oos).

Одноразовый исследовательский скрипт: строит 5-мин панель из свечей, учит
HistGB на discovery (с purge 1ч), проверяет на validation и OOS.
"""
import glob, subprocess, numpy as np, polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

R='/home/vlad/Документы/построение'
turn=[]
for f in glob.glob(f'{R}/collector/data/klines/linear/*/2026-11.parquet'):
    sym=f.split('/')[-2]
    try: t=pl.scan_parquet(f).select(pl.col('turnover').sum()).collect().item()
    except Exception: continue
    turn.append((sym,t))
turn.sort(key=lambda x:-x[1]); syms={s for s,_ in turn[:120]}
months=('2026-09.parquet','2026-10.parquet','2026-11.parquet','2026-12.parquet')
kf=[f for f in glob.glob(f'{R}/collector/data/klines/linear/*/*.parquet')
    if f.split('/')[-2] in syms and f.split('/')[-1] in months]
k=(pl.scan_parquet(kf, include_file_paths='path').select(['open_time','close','high','low','turnover','path'])
   .with_columns(pl.col('path').str.split('/').list.get(-2).alias('symbol'),
                 (pl.col('open_time').dt.epoch('ms')//300_000).alias('b')).collect())
p=(k.group_by(['symbol','b']).agg(pl.col('close').last(), pl.col('high').max().alias('high'),
                                  pl.col('low').min().alias('low'), pl.col('turnover').sum())
   .sort(['symbol','b']))
c=pl.col('close'); o='symbol'
p=p.with_columns([
  (c/c.shift(3).over(o)-1).alias('r15'),(c/c.shift(12).over(o)-1).alias('r60'),
  (c/c.shift(48).over(o)-1).alias('r240'),(c/c.shift(288).over(o)-1).alias('r24'),
  (c.shift(-12).over(o)/c-1).alias('f60'),
  ((c-c.rolling_mean(12).over(o))/(c.rolling_std(12).over(o)+1e-12)).alias('z60'),
  ((c-pl.col('low').rolling_min(12).over(o))/(pl.col('high').rolling_max(12).over(o)-pl.col('low').rolling_min(12).over(o)+1e-12)).alias('pos60'),
  (c.rolling_std(12).over(o)/(c.rolling_mean(12).over(o)+1e-12)).alias('vol'),
  (pl.col('turnover').rolling_sum(12).over(o)/(pl.col('turnover').rolling_mean(288).over(o)+1e-12)).alias('vr'),
  (c/pl.col('high').rolling_max(288).over(o)-1).alias('dd'),
  pl.from_epoch(pl.col('b')*300_000,time_unit='ms').alias('t')])
p=p.with_columns([(pl.col('vol')/pl.col('vol').rolling_median(288).over(o)).alias('volreg'),
                  pl.col('t').dt.strftime('%Y-%m-%d').alias('date'), pl.col('t').dt.hour().alias('hour')])
btc=p.filter(pl.col('symbol')=='BTCUSDT').select(['b','r60','vol']).rename({'r60':'br60','vol':'bvol'})
p=p.join(btc,on='b',how='left').with_columns([(pl.col('r60')-pl.col('br60')).alias('resid60'),
                                               (pl.col('r15')-pl.col('br60')).alias('resid15')])
disp=p.group_by('b').agg(pl.col('r60').std().alias('disp'))
p=p.join(disp,on='b',how='left')
# внешний режим: Crypto Fear & Greed (дневной, из data/external)
import sys as _sys
_sys.path.insert(0, R)
from config.settings import FEAR_GREED_CSV
fg=(pl.read_csv(FEAR_GREED_CSV).with_columns(pl.col('date').str.to_date())
    .with_columns((pl.col('value')-pl.col('value').shift(1)).alias('fng_chg'))
    .select(['date','value','fng_chg']).rename({'date':'d','value':'fng'}))
p=p.with_columns(pl.col('date').str.to_date().alias('d')).join(fg,on='d',how='left')
feats=['r15','r60','r240','r24','z60','pos60','vol','volreg','vr','dd','hour','resid15','resid60','br60','bvol','disp','fng','fng_chg']
p=p.filter(pl.col('f60').is_finite())
p=p.with_columns([pl.when(pl.col(f).is_infinite()).then(None).otherwise(pl.col(f)).cast(pl.Float32).alias(f) for f in feats])
print('panel', p.height, 'features', len(feats))

D=('2026-09-07','2026-11-12'); V=('2026-11-12','2026-11-26'); O=('2026-11-26','2026-12-10')
tr=p.filter((pl.col('date')>=D[0])&(pl.col('date')<V[0])).with_columns(pl.col('t').dt.epoch('ms').alias('tms'))
# purge 1h перед validation (цель — 60 мин вперёд)
cut=pl.DataFrame({'t':[__import__('datetime').datetime(2026,11,12)]}).select(pl.col('t').dt.epoch('ms')).item()
tr=tr.filter(pl.col('tms') <= cut-3_600_000)
print('train rows', tr.height)
X=tr.select(feats).to_numpy(); y=tr['f60'].to_numpy()
m=HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=300,
                                l2_regularization=1.0, random_state=0)
m.fit(X,y)
lin=make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=10.0))
lin.fit(X,y)
res={}
for w,(a,b) in (('disc',D),('val',V),('oos',O)):
    d=p.filter((pl.col('date')>=a)&(pl.col('date')<b))
    d=d.with_columns([pl.Series('pred', m.predict(d.select(feats).to_numpy())).cast(pl.Float32),
                      pl.Series('lpred', lin.predict(d.select(feats).to_numpy())).cast(pl.Float32)])
    for tag,col in (('ML','pred'),('Ridge','lpred')):
        dd=d.with_columns((pl.col(col).rank().over('b')/pl.col(col).count().over('b')).alias('pct'))
        top=dd.filter(pl.col('pct')>0.9); bot=dd.filter(pl.col('pct')<0.1)
        dl=top.group_by('date').agg(pl.col('f60').mean()).sort('date')['f60'].to_numpy()
        ds=bot.group_by('date').agg(pl.col('f60').mean()).sort('date')['f60'].to_numpy()
        ic=(dd.group_by('b').agg(pl.corr(col,'f60').alias('ic')).drop_nulls()['ic'].to_numpy())
        n=min(len(dl),len(ds)); 
        if n<5: res[(tag,w)]={'n':n}; continue
        long_net=dl[:n].mean()*1e4-20; ls=(dl[:n]-ds[:n])*1e4-40
        t_long=long_net/(dl[:n].std(ddof=1)/np.sqrt(n)) if dl[:n].std(ddof=1)>0 else 0
        res[(tag,w)]={'long_net20':round(float(long_net),1),'long_t':round(float(t_long),1),
                      'ls_net40':round(float(ls.mean()),1),
                      'ic':round(float(np.nanmean(ic)),4),'days':int(n)}
    print(w, {k:v for k,v in res.items() if k[1]==w})

lines=[f"ML-модель (HistGB) на {len(feats)} признаках, purged walk-forward","",
       "Форвард 60 мин, net 20 б.п. (лонг топ-10%), 40 б.п. (лонг-шорт)",""]
for tag in ('ML','Ridge'):
    for w in ('disc','val','oos'):
        r=res.get((tag,w),{})
        if 'long_net20' in r:
            lines.append(f"{tag} {w}: long {r['long_net20']:+.1f} bp (t={r['long_t']:+.1f}); L-S {r['ls_net40']:+.1f} bp; IC {r['ic']:+.3f}")
        else: lines.append(f"{tag} {w}: мало данных")
body="\n".join(lines); raw=body.encode()
if len(raw)>3800: body=raw[:3797].decode('utf-8','ignore')+"..."
subprocess.run(["curl","-sS","-H","Title: ML-модель: результаты","-H","Tags: chart_with_upwards_trend","-d",body,"https://ntfy.sh/openagent_trade"],timeout=30)
print(body)

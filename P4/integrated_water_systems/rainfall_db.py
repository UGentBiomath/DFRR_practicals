"""Relational rainfall archive; user-supplied Ghent daily observations 1950–2025."""
from pathlib import Path
import sqlite3
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent.parent
DB=HERE/'data'/'rainfall.sqlite'
CSV=HERE/'data'/'gent_daily_rainfall_1950_2025.csv'

def initialize_database(csv_path=CSV, db_path=DB):
    df=pd.read_csv(csv_path).rename(columns={'time':'date'})
    df=df[['date','longitude','latitude','rain_mm']].copy()
    df['date']=pd.to_datetime(df.date).dt.strftime('%Y-%m-%d')
    if df.date.duplicated().any() or df.rain_mm.isna().any() or (df.rain_mm<0).any():
        raise ValueError('Rainfall observations must be unique, complete and nonnegative')
    Path(db_path).parent.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(db_path) as con:
        df.to_sql('daily_rainfall',con,if_exists='replace',index=False)
        con.execute('CREATE UNIQUE INDEX IF NOT EXISTS idx_rain_date ON daily_rainfall(date)')
    return len(df)

def query_rainfall(start='2020-01-01',days=365,db_path=DB):
    with sqlite3.connect(db_path) as con:
        frame=pd.read_sql_query('SELECT date,rain_mm FROM daily_rainfall WHERE date>=? ORDER BY date LIMIT ?',con,params=(str(start),int(days)))
    if len(frame)!=days:raise ValueError(f'Only {len(frame)} days available for {start}; requested {days}')
    return frame

def year_statistics(db_path=DB):
    with sqlite3.connect(db_path) as con:
        return pd.read_sql_query("SELECT substr(date,1,4) AS year, SUM(rain_mm) AS annual_mm, AVG(rain_mm) AS mean_daily_mm, SUM(CASE WHEN rain_mm<1 THEN 1 ELSE 0 END) AS dry_days FROM daily_rainfall GROUP BY substr(date,1,4) ORDER BY year",con)

def scenario(year,days=90,db_path=DB):
    return query_rainfall(f'{year}-01-01',days,db_path).rain_mm.to_numpy(float)

def representative_years(db_path=DB):
    y=year_statistics(db_path);y=y[(y.year.astype(int)>=1950)&(y.year.astype(int)<=2025)]
    return {'dry':int(y.loc[y.annual_mm.idxmin(),'year']), 'median':int(y.iloc[(y.annual_mm-y.annual_mm.median()).abs().argmin()].year),'wet':int(y.loc[y.annual_mm.idxmax(),'year'])}

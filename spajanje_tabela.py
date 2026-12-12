import pandas as pd
import numpy as np

# 1. Učitavanje četiri godine i imenovanje kolona
kolone = [
    'id_nezgode', 'policijska_uprava', 'opstina', 'datum_vreme',
    'lon', 'lat', 'vrsta_nezgode', 'tip_nezgode', 'opis_nezgode'
]

fajlovi = [
    ('data/nez-opendata-2022-20230125.xlsx', 2022),
    ('data/nez-opendata-2023-20240125.xlsx', 2023),
    ('data/nez-opendata-2024-20250125.xlsx', 2024),
    ('data/nez-opendata-2025-20260125.xlsx', 2025),
]

lista_df = []
for putanja, godina in fajlovi:
    xls = pd.ExcelFile(putanja)
    df_g = pd.read_excel(putanja, sheet_name=xls.sheet_names[0], header=None, names=kolone)
    df_g['godina'] = godina
    lista_df.append(df_g)

df = pd.concat(lista_df, ignore_index=True)
print(f"1. Učitano ukupno zapisa: {len(df)}")

# 2a. Popravka celobrojnih koordinata iz 2024. godine
def popravi_koordinatu(val, min_v, max_v):
    if pd.isna(val):
        return np.nan
    v = float(val)
    if min_v <= v <= max_v:
        return v
    while abs(v) > max_v:
        v /= 10.0
    return v if min_v <= v <= max_v else np.nan

mask_2024 = df['godina'] == 2024
df.loc[mask_2024, 'lon'] = df.loc[mask_2024, 'lon'].apply(lambda x: popravi_koordinatu(x, 18.8, 23.1))
df.loc[mask_2024, 'lat'] = df.loc[mask_2024, 'lat'].apply(lambda x: popravi_koordinatu(x, 41.8, 46.2))

izbaceni = df['lon'].isna() | df['lat'].isna()
print(f"2a. Izbačeno nepopravljivih zapisa (2024): {izbaceni.sum()}")
df = df.dropna(subset=['lon', 'lat']).reset_index(drop=True)

# 2b. Provera koordinata po opštinama (> 50 km od medijane opštine)
medijana_opstina = df.groupby('opstina')[['lon', 'lat']].transform('median')
R = 6371.0  # Poluprečnik Zemlje u km
lat1, lon1 = np.radians(df['lat']), np.radians(df['lon'])
lat2, lon2 = np.radians(medijana_opstina['lat']), np.radians(medijana_opstina['lon'])

# izračunavanje najkraće udaljenosti po površini Zemlje
a = np.sin((lat2 - lat1) / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2)**2
udaljenost_km = 2 * R * np.arcsin(np.sqrt(a))

outlieri = udaljenost_km > 50.0
print(f"2b. Zamenjeno outlier koordinata (> 50 km od medijane opštine): {outlieri.sum()}")
df.loc[outlieri, ['lon', 'lat']] = medijana_opstina.loc[outlieri, ['lon', 'lat']].values

# 3. Spajanje ponovljenih ID-jeva (isti ID, datum/vreme i vrsta nezgode)
df_spojeno = df.groupby(['id_nezgode', 'datum_vreme', 'vrsta_nezgode'], as_index=False).agg({
    'policijska_uprava': 'first',
    'opstina': 'first',
    'lon': 'first',
    'lat': 'first',
    # za izbacivanje duplikata iz liste uz očuvanje originalnog redosleda:
    'tip_nezgode': lambda x: ' | '.join(dict.fromkeys(x)),   # čuva jedinstvene tipove razdvojene sa |
    'opis_nezgode': lambda x: ' | '.join(dict.fromkeys(x)),  # čuva jedinstvene opise razdvojene sa |
    'godina': 'first'
})
df_spojeno['broj_zapisa'] = df.groupby(['id_nezgode', 'datum_vreme', 'vrsta_nezgode']).size().values
print(f"3. Broj jedinstvenih nezgoda nakon spajanja duplih ID-jeva: {len(df_spojeno)}")

# 4. Vremenska obeležja (sat kodiran kao sin/cos da 23h i 00h budu blizu)
dt = pd.to_datetime(df_spojeno['datum_vreme'], format='%d.%m.%Y,%H:%M')
df_spojeno['sat'] = dt.dt.hour
df_spojeno['sin_sat'] = np.sin(2 * np.pi * df_spojeno['sat'] / 24.0)
df_spojeno['cos_sat'] = np.cos(2 * np.pi * df_spojeno['sat'] / 24.0)
df_spojeno['dan_u_nedelji'] = dt.dt.dayofweek          # 0 = Ponedeljak ... 6 = Nedelja
df_spojeno['vikend'] = (df_spojeno['dan_u_nedelji'] >= 5).astype(int)
df_spojeno['mesec'] = dt.dt.month

# Određivanje dan / noć iz vremena izlaska/zalaska sunca, na osnovu lokacije i datuma nezgode 
def je_letnje_vreme(ts):
    y = ts.year
    mar31 = pd.Timestamp(year=y, month=3, day=31)
    start_dst = mar31 - pd.Timedelta(days=(mar31.weekday() + 1) % 7) + pd.Timedelta(hours=2)
    oct31 = pd.Timestamp(year=y, month=10, day=31)
    end_dst = oct31 - pd.Timedelta(days=(oct31.weekday() + 1) % 7) + pd.Timedelta(hours=3)
    return start_dst <= ts < end_dst

doy = dt.dt.dayofyear.values
utc_offset = np.array([2 if je_letnje_vreme(t) else 1 for t in dt])
utc_hour = df_spojeno['sat'].values - utc_offset

# gamma = ugao dela godine
gamma = 2 * np.pi / 365.0 * (doy - 1 + (utc_hour - 12) / 24.0)

# formule (iz NOAA algoritma) koje služe da se za bilo koji dan u godini (gamma) izračuna tačan položaj Sunca
eqtime = 229.18 * (
    0.000075 + 0.001868 * np.cos(gamma) - 0.032077 * np.sin(gamma)
    - 0.014615 * np.cos(2 * gamma) - 0.040849 * np.sin(2 * gamma)
)
decl = (
    0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma)
    - 0.006758 * np.cos(2 * gamma) + 0.000907 * np.sin(2 * gamma)
    - 0.002697 * np.cos(3 * gamma) + 0.00148 * np.sin(3 * gamma)
)

# pretvaranje tačnog vremena i koordinata mesta nezgode u ugao visine Sunca na nebu
tst = utc_hour * 60.0 + eqtime + 4.0 * df_spojeno['lon'].values # jer se Zemlja okrene za 1° svaka 4 minuta
ha = np.radians((tst / 4.0) - 180.0) # Pretvara sunčevo vreme nazad u stepene
lat_rad = np.radians(df_spojeno['lat'].values) # geografska sirina iz ° u rad
cos_zenith = np.sin(lat_rad) * np.sin(decl) + np.cos(lat_rad) * np.cos(decl) * np.cos(ha) # računanje ugla između Sunca i tačke pravo iznad glave posmatrača
solar_elev_deg = 90.0 - np.degrees(np.arccos(np.clip(cos_zenith, -1.0, 1.0))) # visina Sunca iznad horizonta u stepenima

# Sunce je iznad horizonta ako je ugao > -0.833° 
df_spojeno['dan_noc'] = np.where(solar_elev_deg > -0.833, 'dan', 'noc')

import holidays
sr_praznici = holidays.Serbia(years=[2022, 2023, 2024, 2025])
df_spojeno['drzavni_praznik'] = dt.dt.date.isin(sr_praznici).astype(int)

# Čuvanje kompletno očišćenog skupa
df_spojeno.to_csv('data/nezgode_2022_2025_ocisceno.csv', index=False, encoding='utf-8-sig')
print("4. Sačuvano u 'data/nezgode_2022_2025_ocisceno.csv'.")
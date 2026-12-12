import pandas as pd
import numpy as np
import json
import matplotlib
matplotlib.use('Agg')  # Grafikone čuvamo bez otvaranja prozora.
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.stats import binomtest
from sklearn.neighbors import KernelDensity

# 1. Prostorna EDA iz PDF-a; učitavamo već očišćene nezgode.
df = pd.read_csv('data/nezgode_2022_2025_ocisceno.csv')
redosled = ['Sa mat.stetom', 'Sa povredjenim', 'Sa poginulim']
boje = ['#4C72B0', '#DD8452', '#C44E52']
izlaz = Path('rezultati/prostorni_faktori')
izlaz.mkdir(parents=True, exist_ok=True)
sns.set_theme(style='whitegrid')

# Kao u vremenskoj analizi, glavni ishod je nezgoda sa poginulim licima.
# Podaci ne razdvajaju lake i teške povrede, pa ne možemo izdvojiti samo teške povrede.
ukupan_udeo = 100 * df['vrsta_nezgode'].eq('Sa poginulim').mean()

# 2. Beograd određujemo prema policijskoj upravi, a ne prema nazivu opštine.
df['region'] = 'Ostatak Srbije'
df.loc[df['policijska_uprava'] == 'BEOGRAD', 'region'] = 'Beograd'

# Kraći nazivi tipova služe samo prikazu; originalna kolona ostaje nepromenjena.
nazivi_tipova = {
    'SN SA PARKIRANIM VOZILIMA': 'Parkirana vozila',
    'SN SA JEDNIM VOZILOM': 'Jedno vozilo',
    'SN SA NAJMANjE DVA VOZILA – BEZ SKRETANjA': 'Dva+ vozila, bez skretanja',
    'SN SA NAJMANjE DVA VOZILA – SKRETANjE ILI PRELAZAK': 'Dva+ vozila, skretanje/prelazak',
    'SN SA PEŠACIMA': 'Pešaci'}
tipovi = list(nazivi_tipova.values()) + ['Više tipova']
df['tip_analiza'] = df['tip_nezgode'].replace(nazivi_tipova)
# Nezgoda sa više tipova ostaje jedan red, bez ponovnog brojanja u više grupa.
df.loc[df['tip_nezgode'].str.contains(' | ', regex=False), 'tip_analiza'] = 'Više tipova'
if not df['tip_analiza'].isin(tipovi).all():
    raise ValueError('Postoji nepoznat tip nezgode; proveriti nazive pre grupisanja.')

# 3. Tabele za sve uprave, opštine i provere Beograda naspram ostatka.
# Za opštine čuvamo i upravu, da odmah vidimo kojoj upravi pripadaju.
tabele = {}
for ime, grupe in [('policijske_uprave', ['policijska_uprava']),
                   ('opstine', ['policijska_uprava', 'opstina']),
                   ('beograd_ostatak', ['region']),
                   ('policijske_uprave_po_godinama', ['godina', 'policijska_uprava']),
                   ('beograd_ostatak_po_godinama', ['godina', 'region']),
                   ('beograd_ostatak_po_tipu', ['region', 'tip_analiza']),
                   ('beograd_ostatak_dan_noc', ['region', 'dan_noc'])]:
    broj = pd.crosstab([df[k] for k in grupe], df['vrsta_nezgode']).reindex(
        columns=redosled, fill_value=0)
    tabela = pd.crosstab([df[k] for k in grupe], df['vrsta_nezgode'],
                        normalize='index').reindex(columns=redosled, fill_value=0) * 100
    # Imenilac je broj svih nezgoda u konkretnoj upravi, opštini ili regionu.
    tabela['Ukupno nezgoda'] = broj.sum(axis=1)
    for klasa in redosled:
        tabela[f'{klasa} (broj)'] = broj[klasa]
    if 'tip_analiza' in grupe:
        # Ovo je drugačiji procenat: koliko je taj tip zastupljen među SVIM nezgodama grupe.
        tabela['Zastupljenost tipa (%)'] = 100 * tabela['Ukupno nezgoda'] / tabela.groupby(
            level=0)['Ukupno nezgoda'].transform('sum')
    # Wilson interval opisuje neizvesnost procene fatalnog udela, posebno u malim grupama.
    # Od funkcije binomtest koristimo samo interval, ne rezultat testa.
    intervali = [binomtest(int(k), int(n)).proportion_ci(confidence_level=0.95, method='wilson')
                 for k, n in zip(tabela['Sa poginulim (broj)'], tabela['Ukupno nezgoda'])]
    tabela['Donja granica 95% IP (%)'] = [100 * ip.low for ip in intervali]
    tabela['Gornja granica 95% IP (%)'] = [100 * ip.high for ip in intervali]
    # Rangiramo po zabeleženom udelu; to nije dokaz da se susedne grupe zaista razlikuju.
    tabela = tabela.sort_values('Sa poginulim', ascending=False)
    # Godišnji rang pokazuje da zbirne vodeće uprave nisu stalno pri vrhu.
    if ime == 'policijske_uprave_po_godinama':
        tabela['Rang u godini'] = tabela.groupby(level='godina')['Sa poginulim'].rank(
            method='min', ascending=False).astype(int)
    tabela.to_csv(izlaz / f'{ime}.csv', encoding='utf-8-sig')
    tabele[ime] = tabela

print(f'Analizirano nezgoda: {len(df):,}; ukupan fatalni udeo: {ukupan_udeo:.2f}%')
print('\n=== NAJVEĆI FATALNI UDELI PO UPRAVAMA (%) ===')
print(tabele['policijske_uprave'][['Sa poginulim', 'Sa poginulim (broj)', 'Ukupno nezgoda']].head(5).round(2))
print('\n=== NAJVEĆI FATALNI UDELI PO OPŠTINAMA (%) ===')
print(tabele['opstine'][['Sa poginulim', 'Sa poginulim (broj)', 'Ukupno nezgoda']].head(5).round(2))

# 4. Grafikoni sa intervalima: sve uprave i 15 opština sa najvećim zabeleženim udelom.
# Sve opštine ostaju u CSV-u; nijednu ne izbacujemo zbog malog broja nezgoda.
for ime, tabela, naslov, visina in [
        ('grafik_1_policijske_uprave.png', tabele['policijske_uprave'],
         'Fatalni udeli po policijskim upravama (2022–2025)', 12),
        ('grafik_2_opstine.png', tabele['opstine'].head(15),
         '15 opština sa najvećim zabeleženim fatalnim udelom (2022–2025)', 8)]:
    # Najveći udeo ide na vrh slike; poslednji nivo oznake reda je naziv uprave/opštine.
    prikaz = tabela.sort_values('Sa poginulim')
    nazivi = prikaz.index.get_level_values(-1)
    oznake = [f'{naziv} ({int(k)}/{int(n)})' for naziv, k, n in
              zip(nazivi, prikaz['Sa poginulim (broj)'], prikaz['Ukupno nezgoda'])]
    # Dužina linije levo i desno od tačke dobija se iz granica intervala.
    greske = [prikaz['Sa poginulim'] - prikaz['Donja granica 95% IP (%)'],
              prikaz['Gornja granica 95% IP (%)'] - prikaz['Sa poginulim']]
    fig, ax = plt.subplots(figsize=(12, visina))
    ax.errorbar(prikaz['Sa poginulim'], range(len(prikaz)), xerr=greske,
                fmt='o', color=boje[2], capsize=3, label='Udeo i 95% interval poverenja')
    # Referentna linija je fatalni udeo u celom očišćenom skupu.
    ax.axvline(ukupan_udeo, color='#555555', linestyle='--',
               label=f'Ukupan udeo u skupu: {ukupan_udeo:.2f}%')
    ax.set_yticks(range(len(prikaz)), oznake)
    # Tačne procente ispisujemo desno od intervala.
    for y, (udeo, gornja) in enumerate(zip(prikaz['Sa poginulim'], prikaz['Gornja granica 95% IP (%)'])):
        ax.text(gornja + .12, y, f'{udeo:.2f}%', va='center', fontsize=9)
    ax.set_xlim(0, prikaz['Gornja granica 95% IP (%)'].max() * 1.15 + .5)
    ax.set_title(naslov)
    ax.set_xlabel('Udeo nezgoda sa poginulima (%)')
    ax.set_ylabel('')
    ax.legend(loc='lower right', fontsize=9)
    fig.text(.5, .025, 'U zagradama: fatalne / sve nezgode. Šira linija znači manje preciznu procenu.',
             ha='center', fontsize=10)
    plt.tight_layout(rect=(0, .06, 1, 1))
    plt.savefig(izlaz / ime, dpi=200)
    plt.close(fig)

# 5. Beograd naspram ostatka: sve tri klase, pa posebno fatalni udeo sa intervalima.
beograd = tabele['beograd_ostatak'].reindex(['Beograd', 'Ostatak Srbije'])
fig, axes = plt.subplots(1, 2, figsize=(13, 6))
beograd[redosled].plot(kind='bar', stacked=True, color=boje, ax=axes[0], rot=0)
axes[0].set_title('Beograd i ostatak: udeli tri klase')
axes[0].set_ylabel('Udeo nezgoda (%)')
axes[0].set_xlabel('')
axes[0].legend(loc='upper center', bbox_to_anchor=(.5, -.15), ncol=3, fontsize=8)
greske = [beograd['Sa poginulim'] - beograd['Donja granica 95% IP (%)'],
          beograd['Gornja granica 95% IP (%)'] - beograd['Sa poginulim']]
axes[1].errorbar([0, 1], beograd['Sa poginulim'], yerr=greske,
                 fmt='o', color=boje[2], capsize=5)
axes[1].set_xticks([0, 1], [f'{naziv}\nn={int(n)}' for naziv, n in zip(beograd.index, beograd['Ukupno nezgoda'])])
axes[1].set_title('Fatalni udeo i 95% interval poverenja')
axes[1].set_ylabel('Udeo nezgoda sa poginulima (%)')
axes[1].set_xlim(-.3, 1.3)
axes[1].set_ylim(0, beograd['Gornja granica 95% IP (%)'].max() * 1.3)
for x, (udeo, gornja) in enumerate(zip(beograd['Sa poginulim'], beograd['Gornja granica 95% IP (%)'])):
    axes[1].text(x, gornja + .07, f'{udeo:.2f}%', ha='center')
fig.suptitle('Beograd naspram ostatka Srbije (2022–2025)')
fig.text(.5, .025, 'Beograd = policijska uprava BEOGRAD. Poređenje udela među evidentiranim nezgodama.',
         ha='center', fontsize=10)
plt.tight_layout(rect=(0, .07, 1, .95))
plt.savefig(izlaz / 'grafik_3_beograd_ostatak.png', dpi=200)
plt.close(fig)
print('\n=== BEOGRAD I OSTATAK SRBIJE (%) ===')
print(beograd[redosled + ['Ukupno nezgoda']].round(2))

# 6. Godišnje provere: Beograd/ostatak i tri uprave sa najvećim zbirnim udelima.
# Ukupan udeo računamo za svaku godinu posebno, kao referencu za poređenje.
godisnji_udeo = pd.crosstab(df['godina'], df['vrsta_nezgode'], normalize='index')['Sa poginulim'] * 100
for ime, tabela, faktor, odabrane, naslov in [
        ('grafik_4_beograd_po_godinama.png', tabele['beograd_ostatak_po_godinama'],
         'region', ['Beograd', 'Ostatak Srbije'], 'Beograd i ostatak Srbije po godinama'),
        ('grafik_5_uprave_po_godinama.png', tabele['policijske_uprave_po_godinama'],
         'policijska_uprava', ['LESKOVAC', 'BOR', 'PANČEVO'], 'Leskovac, Bor i Pančevo po godinama')]:
    godisnje = tabela.reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for naziv in odabrane:
        # Svaka linija predstavlja jednu grupu, sa intervalom oko svakog godišnjeg udela.
        podaci = godisnje[godisnje[faktor] == naziv].sort_values('godina')
        greske = [podaci['Sa poginulim'] - podaci['Donja granica 95% IP (%)'],
                  podaci['Gornja granica 95% IP (%)'] - podaci['Sa poginulim']]
        axes[0].errorbar(podaci['godina'], podaci['Sa poginulim'], yerr=greske,
                         fmt='o-', capsize=4, label=naziv)
    axes[0].plot(godisnji_udeo.index, godisnji_udeo, color='#555555', linestyle='--',
                 label='Ukupan udeo u toj godini')
    axes[0].set_title('Fatalni udeli i 95% intervali poverenja')
    axes[0].set_xlabel('Godina')
    axes[0].set_xticks(godisnji_udeo.index)
    axes[0].set_ylabel('Udeo nezgoda sa poginulima (%)')
    axes[0].set_ylim(bottom=0)
    # Desno prikazujemo imenioce, jer su godišnje grupe manje od zbirnih.
    brojevi = godisnje[godisnje[faktor].isin(odabrane)].set_index(
        ['godina', faktor])['Ukupno nezgoda'].unstack(faktor)[odabrane]
    brojevi.plot(kind='bar', ax=axes[1], rot=0)
    axes[1].set_title('Broj svih nezgoda u grupi (imenilac)')
    axes[1].set_xlabel('Godina')
    axes[1].set_ylabel('Broj nezgoda')
    for ax in axes:
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.15), ncol=2, fontsize=8)
    fig.suptitle(naslov)
    plt.tight_layout(rect=(0, .03, 1, .95))
    plt.savefig(izlaz / ime, dpi=200)
    plt.close(fig)

# 7. Provera po tipu: levo sastav nezgoda, desno fatalni udeli unutar istog osnovnog tipa.
# Kombinacije ostaju zasebna grupa levo i u CSV-u.
boje_tipova = ['#A6CEE3', '#1F78B4', '#B2DF8A', '#33A02C', '#FB9A99', '#BDBDBD']
tabela = tabele['beograd_ostatak_po_tipu']
grupe = ['Beograd', 'Ostatak Srbije']
fig, axes = plt.subplots(1, 2, figsize=(17, 8))
sastav = tabela['Zastupljenost tipa (%)'].unstack('tip_analiza').reindex(index=grupe, columns=tipovi)
sastav.plot(kind='barh', stacked=True, color=boje_tipova, ax=axes[0])
axes[0].invert_yaxis()
# Uz naziv grupe prikazujemo i broj svih njenih nezgoda.
ukupno = tabela['Ukupno nezgoda'].groupby(level=0).sum()
axes[0].set_yticklabels([f'{grupa}\n(n={int(ukupno[grupa])})' for grupa in grupe])
axes[0].set_xlim(0, 100)
axes[0].set_title('Koji tipovi nezgoda su zastupljeni?')
axes[0].set_xlabel('Udeo tipa među svim nezgodama grupe (%)')
axes[0].set_ylabel('')
axes[0].legend(title='Tip nezgode', loc='upper center', bbox_to_anchor=(.5, -.15), ncol=2, fontsize=8)
for i, grupa in enumerate(grupe):
    podaci = tabela.loc[grupa].reindex(tipovi[:-1])
    # Malo razdvajamo tačke iste vrste po visini da se intervali lakše vide.
    y = [j + (i - (len(grupe) - 1) / 2) * .16 for j in range(5)]
    # Za nula fatalnih ishoda uklanjamo samo moguće sitne greške zaokruživanja u dužini linije.
    greske = [(podaci['Sa poginulim'] - podaci['Donja granica 95% IP (%)']).clip(lower=0),
              (podaci['Gornja granica 95% IP (%)'] - podaci['Sa poginulim']).clip(lower=0)]
    axes[1].errorbar(podaci['Sa poginulim'], y, xerr=greske, fmt='o', capsize=3, label=grupa)
axes[1].set_yticks(range(5), tipovi[:-1])
axes[1].invert_yaxis()
axes[1].set_xlim(left=0)
axes[1].set_title('Fatalni udeli unutar istog osnovnog tipa')
axes[1].set_xlabel('Udeo nezgoda sa poginulima (%) i 95% interval')
axes[1].set_ylabel('')
axes[1].legend(loc='upper center', bbox_to_anchor=(.5, -.15), ncol=2, fontsize=8)
fig.suptitle('Beograd i ostatak: provera po tipu nezgode (2022–2025)')
fig.text(.5, .025, 'Svaka nezgoda broji se jednom. Kombinovani tipovi su zasebna grupa; desno su samo osnovni tipovi.',
         ha='center', fontsize=10)
plt.tight_layout(rect=(0, .07, 1, .95))
plt.savefig(izlaz / 'grafik_6_beograd_po_tipu.png', dpi=200)
plt.close(fig)

# 8. Beograd i ostatak poredimo posebno danju i noću, za sve četiri godine zajedno.
tabela = tabele['beograd_ostatak_dan_noc']
grupe = ['Beograd', 'Ostatak Srbije']
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
prikaz = tabela.reset_index()
for period, boja, pomeraj in zip(['dan', 'noc'], boje[:2], [-.18, .18]):
    podaci = prikaz[prikaz['dan_noc'] == period].set_index('region').reindex(grupe)
    # Po dve tačke u svakoj grupi: dan i noć, sa intervalima poverenja.
    x = [i + pomeraj for i in range(len(grupe))]
    greske = [podaci['Sa poginulim'] - podaci['Donja granica 95% IP (%)'],
              podaci['Gornja granica 95% IP (%)'] - podaci['Sa poginulim']]
    axes[0].errorbar(x, podaci['Sa poginulim'], yerr=greske,
                     fmt='o', color=boja, capsize=4, label=period)
    for mesto, udeo, gornja in zip(x, podaci['Sa poginulim'], podaci['Gornja granica 95% IP (%)']):
        axes[0].text(mesto, gornja + .07, f'{udeo:.2f}%', ha='center', fontsize=9)
axes[0].set_title('Fatalni udeli i 95% intervali poverenja')
axes[0].set_ylabel('Udeo nezgoda sa poginulima (%)')
axes[0].set_ylim(0, tabela['Gornja granica 95% IP (%)'].max() * 1.2)
# Desno su brojevi svih nezgoda u istim grupama: imenilac svakog procenta.
brojevi = tabela['Ukupno nezgoda'].unstack('dan_noc').reindex(index=grupe, columns=['dan', 'noc'])
brojevi.plot(kind='bar', color=boje[:2], ax=axes[1], rot=0)
axes[1].set_title('Broj svih nezgoda u grupi (imenilac)')
axes[1].set_ylabel('Broj nezgoda')
for ax in axes:
    ax.set_xticks(range(len(grupe)), grupe)
    ax.set_xlabel('')
    ax.legend(title='Dan/noć', loc='upper center', bbox_to_anchor=(.5, -.18), ncol=2, fontsize=9)
fig.suptitle('Beograd i ostatak: dan i noć (2022–2025)')
plt.tight_layout(rect=(0, .03, 1, .95))
plt.savefig(izlaz / 'grafik_7_beograd_dan_noc.png', dpi=200)
plt.close(fig)

# 9. Poređenje KDE mapa svih i fatalnih nezgoda.
# Kilometri su približni, sa istom lokalnom projekcijom za obe grupe.
km_po_stepenu = 6371.0088 * np.pi / 180
cos_sirine = np.cos(np.radians(44.2))
x = (df['lon'].to_numpy() - 21) * km_po_stepenu * cos_sirine
y = (df['lat'].to_numpy() - 44.2) * km_po_stepenu
lokacije = np.column_stack([x, y])
fatalne = df['vrsta_nezgode'].eq('Sa poginulim').to_numpy()

# Obe grupe koriste istu mrežu od 2 km i istu širinu izglađivanja od približno 10 km.
# Dodajemo po 40 km prostora oko podataka da ne odsečemo rubove KDE-a.
sirina_km = 10
korak_km = 2
mreza_x = np.arange(x.min() - 4 * sirina_km, x.max() + 4 * sirina_km + korak_km, korak_km)
mreza_y = np.arange(y.min() - 4 * sirina_km, y.max() + 4 * sirina_km + korak_km, korak_km)
xx, yy = np.meshgrid(mreza_x, mreza_y)
mreza = np.column_stack([xx.ravel(), yy.ravel()])
gustine = []
for naziv, tacke in [('Sve nezgode', lokacije), ('Nezgode sa poginulima', lokacije[fatalne])]:
    # KDE izglađuje lokacije; svaka grupa je normalizovana svojim brojem nezgoda.
    # atol ubrzava računanje zanemarljivo malih doprinosa udaljenih tačaka.
    kde = KernelDensity(kernel='gaussian', bandwidth=sirina_km, atol=1e-9).fit(tacke)
    gustina = np.exp(kde.score_samples(mreza)).reshape(xx.shape)
    gustine.append(gustina)
    print(f'KDE: {naziv}, n={len(tacke)}, širina={sirina_km} km')

# Za čuvanje i prikaz mrežu vraćamo u geografsku dužinu i širinu.
lon_mreza = xx / (km_po_stepenu * cos_sirine) + 21
lat_mreza = yy / km_po_stepenu + 44.2
# Sirove gustine u CSV-u su u 1/km², a ne udeli fatalnih nezgoda.
pd.DataFrame({'lon': lon_mreza.ravel(), 'lat': lat_mreza.ravel(),
              'gustina_svih': gustine[0].ravel(), 'gustina_fatalnih': gustine[1].ravel()
              }).to_csv(izlaz / 'kde_gustine.csv', index=False)

# Geografska podloga je lokalni izvod Natural Earth podataka; skripta ne traži internet.
podloga = json.loads(Path('data/podloga_mapa.geojson').read_text())
# Gustine delimo istim maksimumom: skala 0–1 je zajednička, nije zasebna za svaku mapu.
gornja_granica = max(gustina.max() for gustina in gustine)
fig, axes = plt.subplots(1, 2, figsize=(12, 9))
for ax, gustina, naslov in zip(axes, gustine,
                             [f'Sve nezgode (n={len(df):,})', f'Sa poginulima (n={fatalne.sum():,})']):
    slika = ax.pcolormesh(lon_mreza, lat_mreza, gustina / gornja_granica,
                          shading='auto', cmap='YlOrRd', vmin=0, vmax=1, rasterized=True)
    # Granice i tri grada su samo orijentiri, ne dodatni podaci o nezgodama.
    for feature in podloga['features']:
        oblik = feature['geometry']
        if oblik['type'] in ['Polygon', 'MultiPolygon']:
            poligoni = [oblik['coordinates']] if oblik['type'] == 'Polygon' else oblik['coordinates']
            for poligon in poligoni:
                for prsten in poligon:
                    koordinate = np.asarray(prsten)
                    ax.plot(koordinate[:, 0], koordinate[:, 1], color='#555555', linewidth=.6)
        elif oblik['type'] == 'Point':
            lon, lat = oblik['coordinates']
            ax.plot(lon, lat, 'o', color='#222222', markersize=3)
            ax.annotate(feature['properties']['name'], (lon, lat), xytext=(4, 4),
                         textcoords='offset points', fontsize=8,
                         bbox={'facecolor': 'white', 'alpha': .75, 'edgecolor': 'none', 'pad': 1})
    ax.set_xlim(lon_mreza.min(), lon_mreza.max())
    ax.set_ylim(lat_mreza.min(), lat_mreza.max())
    # Geografske stepene prikazujemo sa približno jednakim rastojanjima u kilometrima.
    ax.set_aspect(1 / cos_sirine)
    ax.set_title(naslov)
    ax.set_xlabel('Geografska dužina')
    ax.set_ylabel('Geografska širina')
    ax.grid(False)
fig.suptitle('Poređenje prostornih gustina nezgoda (2022–2025)')
fig.subplots_adjust(left=.07, right=.84, bottom=.15, top=.88, wspace=.22)
# Jedna zajednička skala omogućava poređenje boja između mapa.
skala = fig.add_axes([.89, .27, .02, .44])
fig.colorbar(slika, cax=skala, label='Relativna prostorna gustina (zajednička skala)')
fig.text(.5, .07, 'Ista širina KDE: 10 km. Obe grupe normalizovane su svojim brojem nezgoda.\n'
         'Boja pokazuje koncentraciju lokacija, ne fatalni udeo ni rizik po kilometru vožnje.',
         ha='center', fontsize=10)
fig.text(.5, .015, 'Podloga i gradovi: Natural Earth v5.1.2 (public domain). Granice služe za orijentaciju.',
         ha='center', fontsize=8, color='#555555')
plt.savefig(izlaz / 'grafik_8_mape_gustine.png', dpi=200)
plt.close(fig)

print(f'\nGrafikoni i tabele sačuvani su u: {izlaz}')

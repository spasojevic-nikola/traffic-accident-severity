import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Grafikone čuvamo bez otvaranja prozora.
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.stats import chi2_contingency

# 1. Učitavanje već očišćenih podataka; jedan red predstavlja jednu nezgodu.
df = pd.read_csv('data/nezgode_2022_2025_ocisceno.csv')

# Iste nazive klasa koristimo u svim tabelama i na svim grafikonima.
redosled = ['Sa mat.stetom', 'Sa povredjenim', 'Sa poginulim']
boje = ['#4C72B0', '#DD8452', '#C44E52']
dani = ['Pon', 'Uto', 'Sre', 'Čet', 'Pet', 'Sub', 'Ned']
meseci = ['Jan', 'Feb', 'Mar', 'Apr', 'Maj', 'Jun', 'Jul', 'Avg', 'Sep', 'Okt', 'Nov', 'Dec']

# Svi rezultati idu u isti folder; pripremljeni podaci se ne menjaju.
izlaz = Path('rezultati/vremenski_faktori')
izlaz.mkdir(parents=True, exist_ok=True)
sns.set_theme(style='whitegrid')
print(f'Ukupno nezgoda: {len(df):,}')

# 2. Toplotna mapa: udeo nezgoda sa poginulim licima po satu i danu.
# Prvo brojimo SVE nezgode za svaki par (dan, sat).
sat_dan_broj = pd.crosstab(df['dan_u_nedelji'], df['sat']).reindex(
    index=range(7), columns=range(24), fill_value=0)
# Istu tabelu pravimo samo za nezgode sa poginulim licima.
poginuli = df[df['vrsta_nezgode'] == 'Sa poginulim']
sat_dan_poginuli = pd.crosstab(poginuli['dan_u_nedelji'], poginuli['sat']).reindex(
    index=range(7), columns=range(24), fill_value=0)
# Procenat računamo unutar svake ćelije; bez nezgoda ostaje NaN, ne 0%.
sat_dan = 100 * sat_dan_poginuli / sat_dan_broj
sat_dan.to_csv(izlaz / 'sat_dan.csv', encoding='utf-8-sig')
sat_dan_broj.to_csv(izlaz / 'sat_dan_broj.csv', encoding='utf-8-sig')

# Ćelije sadrže procenat i ukupan broj nezgoda n, radi lakšeg tumačenja.
oznake = sat_dan.copy().astype(str)
for dan in range(7):
    for sat in range(24):
        oznake.loc[dan, sat] = (
            f'{sat_dan.loc[dan, sat]:.1f}%\nn={sat_dan_broj.loc[dan, sat]}'
            if sat_dan_broj.loc[dan, sat] > 0 else '')

# Redovi su dani, kolone sati; tamnija boja označava veći fatalni udeo.
fig, ax = plt.subplots(figsize=(18, 6))
sns.heatmap(sat_dan, annot=oznake, fmt='', cmap='YlOrRd', vmin=0,
            yticklabels=dani, annot_kws={'fontsize': 7},
            cbar_kws={'label': 'Udeo nezgoda sa poginulima (%)'}, ax=ax)
ax.set_title('Udeo nezgoda sa poginulim licima po satu i danu (2022–2025)')
ax.set_xlabel('Sat')
ax.set_ylabel('Dan u nedelji')
ax.tick_params(axis='y', rotation=0)
plt.tight_layout()
plt.savefig(izlaz / 'grafik_2_sat_dan.png', dpi=200)
plt.close(fig)

# 3. Dan/noć: broj i udeo sve tri klase unutar svake grupe.
dan_noc_broj = pd.crosstab(df['dan_noc'], df['vrsta_nezgode']).reindex(
    index=['dan', 'noc'], columns=redosled, fill_value=0)
dan_noc = pd.crosstab(df['dan_noc'], df['vrsta_nezgode'], normalize='index').reindex(
    index=['dan', 'noc'], columns=redosled, fill_value=0) * 100
dan_noc_broj.to_csv(izlaz / 'dan_noc_broj.csv', encoding='utf-8-sig')
dan_noc.to_csv(izlaz / 'dan_noc.csv', encoding='utf-8-sig')
print('\n=== UDEO KLASA: DAN/NOĆ (%) ===')
print(dan_noc.round(2))

# Levo prikazujemo sve klase; desno uvećavamo mali fatalni udeo.
fig, axes = plt.subplots(1, 2, figsize=(13, 6))
dan_noc.plot(kind='bar', stacked=True, color=boje, ax=axes[0], rot=0)
axes[0].set_title('Dan/noć: udeo klasa (2022–2025)')
axes[0].set_ylabel('Udeo (%)')
axes[0].set_xlabel('Dan/noć')
axes[0].legend(loc='upper center', bbox_to_anchor=(.5, -.15), ncol=3, fontsize=8)
dan_noc['Sa poginulim'].plot(kind='bar', color=boje[2], ax=axes[1], rot=0)
axes[1].set_title('Dan/noć: udeo nezgoda sa poginulima')
axes[1].set_ylabel('Udeo (%)')
axes[1].set_xlabel('Dan/noć')

# Hi-kvadrat test dobija tabelu 2 × 3 BROJEVA nezgoda, ne procenata.
# Dva reda su dan/noć, tri kolone su klase. Proveravamo da li se raspodele razlikuju.
# chi2 meri odstupanje od istih udela klasa danju i noću; p pomaže da ocenimo značajnost razlike.
# df_test su stepeni slobode: (2 - 1) × (3 - 1) = 2; ocekivano je tabela očekivanih brojeva.
# Yates korekcija važi za jedan stepen slobode, pa se ovde (df=2) ne primenjuje.
chi2, p, df_test, ocekivano = chi2_contingency(dan_noc_broj, correction=False)
# Cramérov V pokazuje jačinu veze; za tabelu 2 × 3 formula je sqrt(chi2 / N).
# len(df) je N, broj svih nezgoda; ** 0.5 znači kvadratni koren.
v = (chi2 / len(df)) ** 0.5
# .3f/.4f određuje broj decimala; .3e prikazuje malu p-vrednost naučnim zapisom.
print(f'\nHi-kvadrat: χ²({df_test})={chi2:.3f}, p={p:.3e}, V={v:.4f}')
# Mali očekivani brojevi mogu biti problem za aproksimaciju testa; ovde je minimum oko 637.
print(f'Najmanja očekivana frekvencija: {ocekivano.min():.2f}')
# Rezultate stavljamo u jedan red CSV-a; index=False izostavlja redni broj reda.
pd.DataFrame([{'chi2': chi2, 'p_vrednost': p, 'stepeni_slobode': df_test,
               'cramer_v': v, 'najmanja_ocekivana_frekvencija': ocekivano.min()}
              ]).to_csv(izlaz / 'hi_kvadrat.csv', index=False)

# Rezultat testa stavljamo uz grafikon na koji se odnosi, da bude spreman za prezentaciju.
zakljucak = ('Raspodele se statistički značajno razlikuju.' if p < 0.05
             else 'Nije potvrđena statistički značajna razlika raspodela.')
fig.text(.5, .035,
         f'Hi-kvadrat test za sve tri klase: χ²({df_test}) = {chi2:.2f}; p = {p:.2e}; V = {v:.3f}\n{zakljucak}',
         ha='center', fontsize=11)
# Ostavimo prostor za rezultat testa ispod grafikona i legende.
plt.tight_layout(rect=(0, .13, 1, 1))
plt.savefig(izlaz / 'grafik_3_dan_noc.png', dpi=200)
plt.close(fig)

# 4. Meseci: za svaki mesec računamo raspodelu klasa kroz sve četiri godine.
mesec_broj = pd.crosstab(df['mesec'], df['vrsta_nezgode']).reindex(
    index=range(1, 13), columns=redosled, fill_value=0)
mesec = pd.crosstab(df['mesec'], df['vrsta_nezgode'], normalize='index').reindex(
    index=range(1, 13), columns=redosled, fill_value=0) * 100
mesec_broj.to_csv(izlaz / 'mesec_broj.csv', encoding='utf-8-sig')
mesec.to_csv(izlaz / 'mesec.csv', encoding='utf-8-sig')

# Meseci su na horizontalnoj osi, procenti na vertikalnoj.
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
mesec.plot(kind='bar', stacked=True, color=boje, ax=axes[0], rot=0)
axes[0].set_title('Meseci: udeo klasa (2022–2025)')
axes[0].set_ylabel('Udeo (%)')
axes[0].set_xlabel('Mesec')
axes[0].set_xticklabels(meseci)
axes[0].legend(loc='upper center', bbox_to_anchor=(.5, -.15), ncol=3, fontsize=8)
mesec['Sa poginulim'].plot(kind='bar', color=boje[2], ax=axes[1], rot=0)
axes[1].set_title('Meseci: udeo nezgoda sa poginulima')
axes[1].set_ylabel('Udeo (%)')
axes[1].set_xlabel('Mesec')
axes[1].set_xticklabels(meseci)
plt.tight_layout()
plt.savefig(izlaz / 'grafik_4_meseci.png', dpi=200)
plt.close(fig)

# 5. Tip dana: praznik ima prioritet, pa se nezgode ne broje u dve grupe.
df['tip_dana'] = 'Radni dan'
df.loc[df['vikend'] == 1, 'tip_dana'] = 'Vikend'
df.loc[df['drzavni_praznik'] == 1, 'tip_dana'] = 'Praznik'
tipovi_dana = ['Radni dan', 'Vikend', 'Praznik']
# Ponovo pravimo zasebnu tabelu brojeva i tabelu procenata.
tip_dana_broj = pd.crosstab(df['tip_dana'], df['vrsta_nezgode']).reindex(
    index=tipovi_dana, columns=redosled, fill_value=0)
tip_dana = pd.crosstab(df['tip_dana'], df['vrsta_nezgode'], normalize='index').reindex(
    index=tipovi_dana, columns=redosled, fill_value=0) * 100
tip_dana_broj.to_csv(izlaz / 'tip_dana_broj.csv', encoding='utf-8-sig')
tip_dana.to_csv(izlaz / 'tip_dana.csv', encoding='utf-8-sig')

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
tip_dana.plot(kind='bar', stacked=True, color=boje, ax=axes[0], rot=0)
axes[0].set_title('Tip dana: udeo klasa (2022–2025)')
axes[0].set_ylabel('Udeo (%)')
axes[0].set_xlabel('Tip dana')
axes[0].legend(loc='upper center', bbox_to_anchor=(.5, -.15), ncol=3, fontsize=8)
tip_dana['Sa poginulim'].plot(kind='bar', color=boje[2], ax=axes[1], rot=0)
axes[1].set_title('Tip dana: udeo nezgoda sa poginulima')
axes[1].set_ylabel('Udeo (%)')
axes[1].set_xlabel('Tip dana')
plt.tight_layout()
plt.savefig(izlaz / 'grafik_5_tip_dana.png', dpi=200)
plt.close(fig)

# 6. Dopunske provere: iste analize ponavljamo za svaku godinu posebno.
provere = izlaz / 'provere'
provere.mkdir(exist_ok=True)
for naziv, grupe in [('sat_dan', [df['dan_u_nedelji'], df['sat']]),
                     ('dan_noc', [df['dan_noc']]), ('mesec', [df['mesec']]),
                     ('tip_dana', [df['tip_dana']])]:
    # Godina je prva oznaka reda, npr. godina pre dana/noći.
    broj = pd.crosstab([df['godina']] + grupe, df['vrsta_nezgode']).reindex(
        columns=redosled, fill_value=0)
    tabela = pd.crosstab([df['godina']] + grupe, df['vrsta_nezgode'],
                        normalize='index').reindex(columns=redosled, fill_value=0) * 100
    # Uz procente dodajemo imenilac i brojeve svake klase, posebno važne za retke ishode.
    tabela['Ukupno nezgoda'] = broj.sum(axis=1)
    for klasa in redosled:
        tabela[f'{klasa} (broj)'] = broj[klasa]
    tabela.to_csv(provere / f'{naziv}_po_godina.csv', encoding='utf-8-sig')

# 7. Jedna dopunska slika: proveravamo da li noćni fatalni udeo ostaje veći kroz godine.
# Čitamo sačuvanu tabelu; prve dve kolone su oznake godine i dana/noći.
po_godinama = pd.read_csv(provere / 'dan_noc_po_godina.csv', index_col=[0, 1])
# Prebacujemo dan/noć u kolone da bismo za svaku godinu dobili po dva stubića.
fatalni_udeo = po_godinama['Sa poginulim'].unstack('dan_noc')[['dan', 'noc']]
broj_nezgoda = po_godinama['Ukupno nezgoda'].unstack('dan_noc')[['dan', 'noc']]
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
# Levo poredimo procente, desno veličine grupa na kojima su izračunati.
fatalni_udeo.plot(kind='bar', color=boje[:2], ax=axes[0], rot=0)
axes[0].set_title('Fatalni udeo: dan/noć po godinama')
axes[0].set_ylabel('Udeo nezgoda sa poginulima (%)')
axes[0].set_xlabel('Godina')
broj_nezgoda.plot(kind='bar', color=boje[:2], ax=axes[1], rot=0)
axes[1].set_title('Broj svih nezgoda u grupi (imenilac)')
axes[1].set_ylabel('Broj nezgoda')
axes[1].set_xlabel('Godina')
# Legende postavljamo ispod panela da ne zaklanjaju stubiće.
for ax in axes:
    ax.legend(title='Dan/noć', loc='upper center', bbox_to_anchor=(.5, -.15), ncol=2)
plt.tight_layout()
plt.savefig(provere / 'grafik_dan_noc_po_godinama.png', dpi=200)
plt.close(fig)

# 8. Meseci po godinama: svaka linija je jedna godina, svaki panel jedna klasa.
po_mesecima = pd.read_csv(provere / 'mesec_po_godina.csv', index_col=[0, 1])
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for klasa, ax in zip(redosled, axes):
    # Meseci postaju redovi, godine kolone; vrednosti su udeli unutar meseca i godine.
    udeli = po_mesecima[klasa].unstack('godina')
    udeli.plot(marker='o', ax=ax)
    ax.set_title(klasa)
    ax.set_xticks(range(1, 13), meseci)
    ax.set_xlabel('Mesec')
    ax.set_ylabel('Udeo nezgoda (%)')
    # Ista godina ima istu boju u sva tri panela; legenda ne prekriva linije.
    ax.legend(title='Godina', loc='upper center', bbox_to_anchor=(.5, -.15), ncol=4, fontsize=8)
fig.suptitle('Mesečni udeli klasa po godinama (2022–2025)')
plt.tight_layout()
plt.savefig(provere / 'grafik_meseci_po_godinama.png', dpi=200)
plt.close(fig)

# 9. Sat × dan po godinama: proveravamo ponavljanje obrazaca sa zbirne mape.
po_satima = pd.read_csv(provere / 'sat_dan_po_godina.csv', index_col=[0, 1, 2])
# Sve četiri mape koriste isti raspon boja, pa ista boja znači isti procenat.
gornja_granica = po_satima['Sa poginulim'].max()
fig, axes = plt.subplots(2, 2, figsize=(18, 10))
for godina, ax in zip(sorted(df['godina'].unique()), axes.flat):
    # Za svaku godinu pravimo matricu sa 7 dana i 24 sata.
    udeli = po_satima.loc[godina, 'Sa poginulim'].unstack('sat').reindex(
        index=range(7), columns=range(24))
    # Prikazujemo procente; broj nezgoda ostaje u odgovarajućoj CSV tabeli.
    sns.heatmap(udeli, annot=True, fmt='.1f', cmap='YlOrRd', vmin=0, vmax=gornja_granica,
                xticklabels=True, yticklabels=dani, annot_kws={'fontsize': 7},
                cbar_kws={'label': 'Udeo sa poginulima (%)'}, ax=ax)
    ax.set_title(str(godina))
    ax.set_xlabel('Sat')
    ax.set_ylabel('Dan u nedelji')
    ax.tick_params(axis='both', rotation=0)
fig.suptitle('Udeo nezgoda sa poginulim licima: sat × dan po godinama')
fig.text(.5, .02, 'Ista skala boja na svim mapama. Vrednosti su procenti; brojevi nezgoda su u sat_dan_po_godina.csv.',
         ha='center', fontsize=11)
plt.tight_layout(rect=(0, .05, 1, .96))
plt.savefig(provere / 'grafik_sat_dan_po_godinama.png', dpi=200)
plt.close(fig)

# 10. Tip dana po godinama: poredimo fatalne udele i veličine grupa.
po_tipovima = pd.read_csv(provere / 'tip_dana_po_godina.csv', index_col=[0, 1])
# Za svaku godinu dobijamo po tri stubića: radni dan, vikend i praznik.
fatalni_udeo = po_tipovima['Sa poginulim'].unstack('tip_dana')[tipovi_dana]
broj_nezgoda = po_tipovima['Ukupno nezgoda'].unstack('tip_dana')[tipovi_dana]
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fatalni_udeo.plot(kind='bar', color=boje, ax=axes[0], rot=0)
axes[0].set_title('Fatalni udeo: tip dana po godinama')
axes[0].set_ylabel('Udeo nezgoda sa poginulima (%)')
broj_nezgoda.plot(kind='bar', color=boje, ax=axes[1], rot=0)
axes[1].set_title('Broj svih nezgoda u grupi (imenilac)')
axes[1].set_ylabel('Broj nezgoda')
for ax in axes:
    ax.set_xlabel('Godina')
    ax.legend(title='Tip dana', loc='upper center', bbox_to_anchor=(.5, -.15), ncol=3, fontsize=8)
plt.tight_layout()
plt.savefig(provere / 'grafik_tip_dana_po_godinama.png', dpi=200)
plt.close(fig)

# 11. Tip dana × dan/noć: proveravamo vikend razliku odvojeno danju i noću.
broj = pd.crosstab([df['tip_dana'], df['dan_noc']], df['vrsta_nezgode']).reindex(
    columns=redosled, fill_value=0)
tabela = pd.crosstab([df['tip_dana'], df['dan_noc']], df['vrsta_nezgode'],
                    normalize='index').reindex(columns=redosled, fill_value=0) * 100
# Čuvamo i brojnike i imenioce, da procente možemo proveriti.
tabela['Ukupno nezgoda'] = broj.sum(axis=1)
for klasa in redosled:
    tabela[f'{klasa} (broj)'] = broj[klasa]
tabela.to_csv(provere / 'tip_dana_dan_noc.csv', encoding='utf-8-sig')

# Svaki tip dana dobija dva stubića: dan i noć, za sve četiri godine zajedno.
fatalni_udeo = tabela['Sa poginulim'].unstack('dan_noc').reindex(
    index=tipovi_dana, columns=['dan', 'noc'])
broj_nezgoda = tabela['Ukupno nezgoda'].unstack('dan_noc').reindex(
    index=tipovi_dana, columns=['dan', 'noc'])
fig, axes = plt.subplots(1, 2, figsize=(13, 6))
fatalni_udeo.plot(kind='bar', color=boje[:2], ax=axes[0], rot=0)
axes[0].set_title('Fatalni udeo: tip dana × dan/noć (2022–2025)')
axes[0].set_ylabel('Udeo nezgoda sa poginulima (%)')
# Ispisujemo procente iznad stubića da se male razlike lakše uporede.
for bar in axes[0].patches:
    axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + .03,
                 f'{bar.get_height():.2f}%', ha='center', fontsize=9)
axes[0].set_ylim(0, fatalni_udeo.max().max() * 1.15)
broj_nezgoda.plot(kind='bar', color=boje[:2], ax=axes[1], rot=0)
axes[1].set_title('Broj svih nezgoda u grupi (imenilac)')
axes[1].set_ylabel('Broj nezgoda')
for ax in axes:
    ax.set_xlabel('Tip dana')
    ax.legend(title='Dan/noć', loc='upper center', bbox_to_anchor=(.5, -.15), ncol=2)

# 12. Dva testa: vikend naspram radnih dana, posebno danju i noću.
# Za svaki test imamo 2 reda (radni dan/vikend) i 2 kolone (fatalne/ostale nezgode).
# Praznici su zasebna grupa i ne ulaze u ova dva poređenja.
testovi = []
poruke = []
for period in ['dan', 'noc']:
    grupe = [tabela.loc[('Radni dan', period)], tabela.loc[('Vikend', period)]]
    # Test koristi brojeve nezgoda, a ne procente.
    kontingencija = [[int(red['Sa poginulim (broj)']),
                     int(red['Ukupno nezgoda'] - red['Sa poginulim (broj)'])] for red in grupe]
    chi2_test, p_test, df_test, ocekivano_test = chi2_contingency(kontingencija, correction=False)
    # Pošto radimo dva poređenja, udvostručujemo p-vrednost (Bonferroni korekcija).
    # Time smanjujemo mogućnost da neku razliku slučajno proglasimo značajnom.
    p_prilagodjeno = min(1.0, 2 * p_test)
    znacajno = p_prilagodjeno < 0.05
    testovi.append({'dan_noc': period,
                    'radni_dan_fatalne': kontingencija[0][0], 'radni_dan_ostale': kontingencija[0][1],
                    'vikend_fatalne': kontingencija[1][0], 'vikend_ostale': kontingencija[1][1],
                    'razlika_procentnih_poena': grupe[1]['Sa poginulim'] - grupe[0]['Sa poginulim'],
                    'chi2': chi2_test, 'stepeni_slobode': df_test, 'p_vrednost': p_test,
                    'p_prilagodjeno_za_dva_testa': p_prilagodjeno,
                    'najmanja_ocekivana_frekvencija': ocekivano_test.min(), 'znacajno': znacajno})
    zakljucak = 'razlika je značajna' if znacajno else 'značajnost razlike nije potvrđena'
    poruke.append(f'{period}: p = {p_prilagodjeno:.3g} — {zakljucak}')
    print(f'Vikend naspram radnih dana, {poruke[-1]}')
pd.DataFrame(testovi).to_csv(provere / 'testovi_vikend_radni_dan.csv', index=False)
# Rezultate dodajemo na isti grafikon, jer proveravaju upravo prikazane fatalne udele.
fig.text(.5, .025, 'Vikend naspram radnih dana (fatalne/ostale); p prilagođeno za dva testa:\n'
         + '\n'.join(poruke), ha='center', fontsize=10)
plt.tight_layout(rect=(0, .17, 1, 1))
plt.savefig(provere / 'grafik_tip_dana_dan_noc.png', dpi=200)
plt.close(fig)

print(f'\nGrafikoni i tabele sačuvani su u: {izlaz}')

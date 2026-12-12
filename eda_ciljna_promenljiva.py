import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Učitavanje očišćenog skupa podataka
df = pd.read_csv('data/nezgode_2022_2025_ocisceno.csv')

# Redosled klasa od najlakše ka najtežoj
redosled = ['Sa mat.stetom', 'Sa povredjenim', 'Sa poginulim']
nazivi_prikaz = ['Materijalna šteta', 'Povređena lica', 'Poginula lica']

# 2. Tabela zastupljenosti (ukupno i po godinama)
ukupno_broj = df['vrsta_nezgode'].value_counts().reindex(redosled)
ukupno_proc = (df['vrsta_nezgode'].value_counts(normalize=True).reindex(redosled) * 100).round(2)

tabela_ukupno = pd.DataFrame({
    'Klasa': nazivi_prikaz,
    'Broj nezgoda': ukupno_broj.values,
    'Udeo (%)': ukupno_proc.values
})
print("=== UKUPNA RASPODELA CILJNE PROMENLJIVE ===")
print(tabela_ukupno.to_string(index=False))

print("\n=== UDEO KLASA PO GODINAMA (%) ===")
po_godinama = (pd.crosstab(df['godina'], df['vrsta_nezgode'], normalize='index')[redosled] * 100).round(2)
po_godinama.columns = nazivi_prikaz
print(po_godinama)

# 3. Crtanje grafikona za prezentaciju
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

boje = ['#4C72B0', '#DD8452', '#C44E52']

# Levi grafik: Ukupan broj nezgoda po klasi sa procentima iznad stubića
bars = axes[0].bar(nazivi_prikaz, ukupno_broj.values, color=boje, width=0.55)
axes[0].set_title('Ukupna zastupljenost klasa (2022–2025)', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Broj nezgoda')
axes[0].set_ylim(0, ukupno_broj.max() * 1.15)

for bar, broj, proc in zip(bars, ukupno_broj.values, ukupno_proc.values):
    axes[0].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1200,
        f"{broj:,}\n({proc:.2f}%)",
        ha='center', va='bottom', fontsize=10, fontweight='bold'
    )

# Desni grafik: Stabilnost udela klasa kroz godine
po_godinama.plot(kind='bar', stacked=True, color=boje, ax=axes[1], width=0.6)
axes[1].set_title('Udeo klasa po godinama (%)', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Procenat (%)')
axes[1].set_xlabel('Godina')
axes[1].tick_params(axis='x', rotation=0)
axes[1].legend(title='Ishod nezgode', loc='upper right')

plt.tight_layout()
plt.savefig('grafik_1_ciljna_promenljiva.png', dpi=300)
plt.show()
print("\nGrafikon je sačuvan kao 'grafik_1_ciljna_promenljiva.png'.")
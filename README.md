# Kripto-modelleme

Binance'te listelenen coinlerin **geçmiş davranış modellerini** çözümleyen, coinleri
davranışlarına göre kümeleyen ve basit stratejileri **komisyon dahil** geçmiş veride
test eden (backtest) bir Python aracı.

## ⚠️ Önce bunu okuyun

- **Geçmiş davranışın tekrarlanacağı garantisi yoktur.** Kripto piyasalarında
  istatistiksel örüntüler (momentum, ortalamaya dönüş vb.) zaman içinde kaybolur
  veya tersine döner. Bu araç bir "para kazanma makinesi" değil, bir **araştırma
  aracıdır**.
- En büyük tuzak **aşırı uyumdur (overfitting)**: yeterince çok strateji denerseniz
  geçmişte "çalışan" bir tane mutlaka bulursunuz; bu gelecekte çalışacağı anlamına
  gelmez. Bu yüzden backtest, veriyi **eğitim/test** olarak böler — eğitimde iyi
  görünüp testte çöken strateji güvenilmezdir.
- Komisyon (%0,1) ve kayma maliyeti hesaba katılır; gerçek işlemde bunlar getiriyi
  ciddi biçimde eritir.
- Bu proje **yatırım tavsiyesi değildir** ve otomatik emir GÖNDERMEZ; yalnızca
  halka açık veriyi okur.

## Kurulum

```bash
pip install -r requirements.txt
```

## Kullanım

```bash
# 1) Hacme göre en likit 50 USDT paritesinin 2 yıllık günlük verisini indir
python -m kripto.cli fetch --top 50 --days 730

# Belirli coinler için:
python -m kripto.cli fetch --symbols BTCUSDT ETHUSDT SOLUSDT

# 2) Davranış profillerini çıkar ve coinleri kümele
python -m kripto.cli analyze

# 3) Stratejileri geçmiş veride test et
python -m kripto.cli backtest --symbol BTCUSDT   # tek coin, detaylı
python -m kripto.cli backtest --all              # tüm coinler, özet tablo
```

Çıktılar `reports/profiller.csv` ve `reports/backtest.csv` dosyalarına yazılır.

## Program ne yapıyor?

### 1. Veri katmanı (`kripto/binance_client.py`)
Binance'in **halka açık** REST API'sinden (API anahtarı gerekmez) OHLCV mum
verisini sayfalayarak indirir ve `data/` klasörüne CSV olarak önbellekler.

### 2. Davranış profili (`kripto/features.py`)
Her coin için "bu coin nasıl hareket ediyor?" sorusunu sayısallaştıran bir profil
çıkarır:

| Metrik | Anlamı |
|---|---|
| `ann_vol` | Yıllıklandırılmış oynaklık — coin ne kadar sert hareket ediyor |
| `hurst` | Hurst üsteli: ~0,5 rastgele, >0,5 **trend eğilimli**, <0,5 **ortalamaya dönen** |
| `autocorr_1/5` | Getirilerin dünkü/haftalık getiriyle ilişkisi (momentum işareti) |
| `skew`, `kurtosis` | Ani sıçrama/çöküş eğilimi |
| `max_drawdown` | Tarihi zirveden en derin düşüş |
| `btc_corr`, `btc_beta` | BTC'yi ne kadar takip ediyor |
| `volume_ret_corr` | Hacim patlamalarının sert hareketlerle ilişkisi |

### 3. Kümeleme (`kripto/behavior.py`)
Profiller normalize edilip **KMeans** ile kümelenir (küme sayısı silüet skoruyla
otomatik seçilir). Her küme okunabilir bir etiket alır: örn. *"çok oynak, trend
eğilimli"* veya *"sakin, ortalamaya dönen"*. Profiline göre her coin için önce
denenecek strateji ailesi önerilir (momentum ↔ ortalamaya dönüş).

### 4. Backtest (`kripto/backtest.py`, `kripto/strategy.py`)
İki örnek strateji + kıyas ölçütü:

- **momentum**: 20/50 günlük hareketli ortalama kesişimi
- **mean_reversion**: RSI < 30'da al, RSI > 55'te sat
- **buy_hold**: al-tut (kıyas)

Backtest tasarımı bilinçli olarak muhafazakâr:
- Sinyal t gününde üretilir, **t+1 gününün getirisine** uygulanır (ileri bakma
  yanlılığı yok).
- Her alım-satımda komisyon + kayma düşülür.
- Veri zaman sıralı olarak **eğitim (%70) / test (%30)** bölünür; iki dönemin
  metrikleri yan yana raporlanır.

## Yol haritası (sonraki adımlar)

- [ ] Saatlik/4 saatlik veriyle daha kısa vadeli örüntü analizi
- [ ] Walk-forward doğrulama (kayan pencere ile tekrar eden eğitim/test)
- [ ] Rejim tespiti (boğa/ayı/yatay dönemlerde davranışın değişimi)
- [ ] Portföy seviyesi backtest (aynı anda birden çok coin, pozisyon boyutlama)
- [ ] Testnet üzerinde kâğıt-alım-satım (paper trading) entegrasyonu

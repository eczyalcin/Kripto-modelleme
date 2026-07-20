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

# Belirli coinler veya saatlik veri için:
python -m kripto.cli fetch --symbols BTCUSDT ETHUSDT SOLUSDT
python -m kripto.cli fetch --interval 1h --days 90

# 2) Davranış profillerini çıkar ve coinleri kümele
python -m kripto.cli analyze                 # günlük
python -m kripto.cli analyze --interval 1h   # saatlik (kısa vadeli örüntüler)

# 3) Stratejileri geçmiş veride test et
python -m kripto.cli backtest --symbol BTCUSDT   # tek coin, detaylı
python -m kripto.cli backtest --all              # tüm coinler, özet tablo

# 4) Walk-forward doğrulama: kayan pencereyle tekrar eden eğitim/seçim/test
python -m kripto.cli walkforward --symbol BTCUSDT   # katman katman detay
python -m kripto.cli walkforward                    # tüm coinlerin özeti

# 5) Boğa/ayı/yatay rejimlerini tespit et, davranışın rejime göre değişimini gör
python -m kripto.cli regime --reference BTCUSDT --window 90

# 6) Çok coinli portföy backtest'i (pozisyon boyutlama dahil)
python -m kripto.cli portfolio --strategy auto --weighting inverse_vol
```

Veri `data/<aralık>/SEMBOL.csv` olarak önbelleklenir; çıktılar `reports/`
altına yazılır (`profiller.csv`, `backtest.csv`, `walkforward.csv`,
`rejimler.csv`, `portfoy.csv`).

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
- **dip_radar**: Dip Radar kuralının basitleştirilmiş hali — zirveden ≥%75
  düşüş VE RSI < 30'da al, RSI > 55'te sat
- **dip_radar_full** (`kripto/dipsignals.py`): tam Dip Radar kuralı — üç
  bileşen uygulamadaki mantık ve varsayılan eşiklerle birebir taşınmıştır:
  boğa RSI uyumsuzluğu (pivot dipler; pivot ancak 3 bar sonra kesinleştiği
  için ileri bakma yanlılığı yok), kapitülasyon (kırmızı mum + 3× hacim +
  2×ATR aralık) ve hacimli dönüş mumu. Giriş: zirveden ≥%75 düşüş VE
  skor ≥ 2; çıkış: RSI > 55. Kapitülasyon/dönüş bileşenleri gerçek
  açılış/yüksek/düşük ister; yalnızca kapanış içeren veride skor sadece
  uyumsuzluktan gelir. Not: hacim/ATR eşikleri uygulamada 4 saatlik mumlara
  göre ayarlıdır; günlük veride kapitülasyon nadiren tetiklenir — bu
  stratejiyi Dip Radar'dan 4s dışa aktarımıyla test etmek en doğrusudur.
- **buy_hold**: al-tut (kıyas)

Backtest tasarımı bilinçli olarak muhafazakâr:
- Sinyal t gününde üretilir, **t+1 gününün getirisine** uygulanır (ileri bakma
  yanlılığı yok).
- Her alım-satımda komisyon + kayma düşülür.
- Veri zaman sıralı olarak **eğitim (%70) / test (%30)** bölünür; iki dönemin
  metrikleri yan yana raporlanır.

### 5. Walk-forward doğrulama (`kripto/walkforward.py`)
Tek eğitim/test bölmesinden daha dürüst bir sınav: pencere kaydırılarak her
katmanda stratejiler yalnızca **o güne kadarki** eğitim verisiyle karşılaştırılır,
eğitimde en iyi Sharpe'ı veren seçilir ve bir **sonraki** test penceresinde
çalıştırılır. Tüm test pencerelerinin birleşik getirisi, "o tarihte
bilebileceklerinle seçim yapsaydın ne olurdu?" sorusunun cevabıdır. Seçilen
stratejinin katmandan katmana sık değişmesi, örüntünün kararsız olduğunun
işaretidir (`strateji_degisimi` kolonu).

### 6. Rejim tespiti (`kripto/regime.py`)
Referans varlığın (varsayılan BTCUSDT) trend penceresindeki getirisine ve uzun
ortalamaya göre konumuna bakarak her barı **boğa / ayı / yatay** olarak
etiketler; sonra her coinin getiri, oynaklık ve momentum eğiliminin rejimden
rejime nasıl değiştiğini raporlar. Boğada momentum çalışan bir coin ayıda
çalışmayabilir — "her zaman geçerli tek model" varsayımı en yaygın hatadır.

### 7. Portföy backtest'i (`kripto/portfolio.py`)
Tek coin yerine tüm evrende eşzamanlı test: sermaye, sinyali aktif coinler
arasında **eşit** veya **ters-volatilite** ağırlığıyla bölüştürülür, tek coine
azami pay sınırı uygulanır (varsayılan %20, kalan nakitte bekler), maliyet
toplam ağırlık değişimi üzerinden düşülür. `--strategy auto` her coine kendi
davranış profilinin önerdiği stratejiyi atar; sonuçlar eşit ağırlıklı al-tut
kıyasıyla birlikte eğitim/test dönemleri için raporlanır.

### Bar aralığı desteği
Tüm komutlar `--interval` alır (`1m`…`1w`). Yıllıklandırma (getiri, volatilite,
Sharpe) bar aralığına göre otomatik ölçeklenir; gösterge pencereleri bar
cinsindendir (günlükte SMA-20 = 20 gün, saatlikte 20 saat), rejim penceresi ise
gün cinsinden verilir ve bara çevrilir.

## Dip Radar entegrasyonu

[Dip Radar](https://github.com/eczyalcin/dip-radar) tarayıcıda çalıştığı için
Binance'e her ortamdan erişebilir; bu depo ise modelleme/backtest motorudur.
İkisi bir dışa/içe aktarma köprüsüyle birleşir:

1. Dip Radar'da bir kripto taraması çalıştırın; tarama bitince görünen
   **"Veriyi dışa aktar (JSON)"** düğmesi, taranan tüm paritelerin ham mum
   verisini (1s/4s/1g) tek dosyada indirir.
2. Dosyayı bu depoya aktarın:

   ```bash
   python -m kripto.cli import --file dipradar_export_2026-07-19.json
   python -m kripto.cli analyze --interval 1d
   python -m kripto.cli walkforward
   ```

Böylece Dip Radar'ın "şu an dipte görünenler" sinyali, bu motorun "bu coin
geçmişte nasıl davranmış, hangi strateji örneklem dışında ayakta kalmış"
analiziyle birleşir. Not: Dip Radar tarama başına ~300 bar indirir; daha uzun
geçmiş gerekiyorsa `fetch` komutuyla doğrudan indirmek daha uygundur.

## Yol haritası (sonraki adımlar)

- [x] Saatlik/4 saatlik veriyle daha kısa vadeli örüntü analizi (`--interval`)
- [x] Rejim tespiti (boğa/ayı/yatay dönemlerde davranışın değişimi)
- [x] Portföy seviyesi backtest (aynı anda birden çok coin, pozisyon boyutlama)
- [x] Walk-forward doğrulama (kayan pencere ile tekrar eden eğitim/test)
- [ ] Testnet üzerinde kâğıt-alım-satım (paper trading) entegrasyonu

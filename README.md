# Türkiye Kredi Temerrüt Tahmini Çalışması

Bu çalışmada `turkiye_2026_temerrut_tahmin_verisi_100k.csv` veri seti kullanılarak müşterilerin kredi ve borç ödemelerinde temerrüde düşme (`Temerrut = 1`) olasılığını tahmin eden bir makine öğrenmesi süreci kurgulandı. Tüm adımlar `data.ipynb` içerisinde sırasıyla hücre hücre ilerleyecek şekilde tutuldu.

## Veri Setinin Durumu ve Eksik / Hatalı Kayıtların Düzenlenmesi

Veri setinde 100.000 müşteri kaydı ve 28 sütun yer alıyor. Hedef değişken olan `Temerrut` sütununda kayıtların yaklaşık %87.1'i normal ödeme (`0`), %12.9'u ise temerrüt (`1`) durumunda. Yani doğrudan göze çarpan bir sınıf dengesizliği mevcut.

İlk bakışta `df_data.isnull().sum()` çıktısında standart `NaN` (boş) hücre görünmüyor. Ancak verinin içeriği kontrol edildiğinde sentetik veri üretiminden kaynaklanan bazı mantıksal tutarsızlıklar ve gizli hatalı kayıtlar tespit edildi:

1. Metin sütunlarında olabilecek boşluk veya tanımsız ifadeler temizlendi.
2. `Musteri_ID` tekil kimlik numarası olduğu için, `Musteri_Adi` ise hem kredi riskiyle ilgisi bulunmadığı hem de veri setinde isim ile `Cinsiyet` sütunu arasında rastgele eşleşmeler olduğu için model veri setinden çıkarıldı.
3. 40 yaşın altında (örneğin 18-25 yaş aralığında) olup `Calisma_Durumu` alanında `Emekli` görünen kayıtlar hatalı kabul edilerek `NaN` yapıldı.
4. `Calisma_Suresi_Yil` veya `Kredi_Gecmisi_Yil` değeri kişinin 18 yaşından sonraki süresini aşan satırlar `NaN` olarak işaretlendi.
5. `Gec_Odeme_Sayisi_12_Ay` değeri `0` olduğu halde `Maksimum_Gecikme_Gunu` sıfırdan büyük girilmiş satırlardaki gecikme günü tutarsızlığı sıfırlandı.
6. `Kredi_Karti_Limiti_TL` ve `Kredi_Tutari_TL` sütunlarındaki `0` değerleri eksik veri olarak değerlendirilmedi; bu değerler müşterinin kredi kartı veya aktif kredisi olmadığını ifade ettiği için korundu ve modele yardımcı olması adına `Kredi_Karti_Var` ile `Aktif_Kredi_Var` adında iki ek sütun üretildi.

Oluşan eksik değerler doldurulurken veri sızıntısı (data leakage) olmaması için önce veri `%70` eğitim, `%15` doğrulama (validation) ve `%15` test olacak şekilde katmanlı (`stratify`) olarak bölündü. Ardından sayısal sütunlardaki eksikler sadece eğitim setinin medyanı ile, kategorik sütunlardaki eksikler ise eğitim setinin en sık geçen değeri (mod) ile dolduruldu.

## Görselleştirme ve Veri Analizi Notları

Notebook içerisinde her grafik ayrı kod alanında incelendi:

- Sınıf dağılımı grafiğinde %12.9'luk temerrüt oranı nedeniyle tek başına Accuracy metriğine güvenilemeyeceği görüldü.
- Gelir ve borç tutarları sağa çarpık bir dağılım gösterirken kredi skoru 640 puan çevresinde dengeli bir dağılıma sahip. Aykırı değer kontrolünde yüksek borç ve gecikme günlerinin gerçek risk sinyali taşıdığı görüldüğü için bu kayıtlar silinmedi.
- Kredi skoru düştükçe ve borç/gelir oranı arttıkça temerrüt oranının belirgin biçimde yükseldiği kutu grafikleriyle doğrulandı.
- Son 12 aydaki geç ödeme sayısı arttıkça ve ödeme oranı düştükçe temerrüt riskinin katlanarak arttığı görüldü.

## Modelleme ve Parametre Seçimi

Ön işleme aşamasında `Egitim_Durumu` sıralı yapıda olduğu için `OrdinalEncoder`, diğer kategorik sütunlar (`Cinsiyet`, `Sehir`, `Calisma_Durumu`, `Sektor`) `OneHotEncoder`, sayısal sütunlar ise `StandardScaler` ile dönüştürüldü.

Doğrulama seti üzerinde dört farklı yapı karşılaştırıldı:

- `DummyClassifier` (çoğunluk sınıfını tahmin eden baz model; yaklaşık %87.1 doğruluk verse de temerrüt yakalama oranı 0'dır)
- `LogisticRegression`
- `RandomForestClassifier`
- `HistGradientBoostingClassifier`

100.000 satırlık tablosal veride hem eğitim hızı hem de doğrusal olmayan değişken etkileşimlerini yakalama başarısı açısından en iyi ROC-AUC, PR-AUC ve F1 sonuçlarını `HistGradientBoostingClassifier` verdi. Sınıf dengesizliğini dengelemek için `class_weight='balanced'` kullanıldı ve `RandomizedSearchCV` (4 katlı `StratifiedKFold`) ile aşağıdaki parametreler tarandı:

- `learning_rate`
- `max_iter`
- `max_leaf_nodes`
- `max_depth`
- `min_samples_leaf`
- `l2_regularization`

En iyi parametre kombinasyonu seçildikten sonra doğrulama seti üzerinde F1 skorunu maksimize eden olasılık eşiği (threshold) belirlendi. Son adımda model eğitim ve doğrulama verisinin birleşimiyle tekrar eğitilip test seti üzerinde değerlendirildi; Confusion Matrix, ROC eğrisi, Precision-Recall eğrisi ve Permutation Importance grafikleri ayrı hücrelerde gösterildi.

## Çalıştırma

Gerekli kütüphaneler `requirements.txt` içinde yer almaktadır (`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`). Sanal ortam aktifken `data.ipynb` dosyasındaki hücreler yukarıdan aşağıya sırayla çalıştırılabilir.

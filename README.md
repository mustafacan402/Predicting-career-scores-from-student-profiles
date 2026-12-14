# Course submission

[Download the complete submission ZIP](English/Career_Score_Complete_EN.zip) or browse the [complete English project](submission/README.md) including the [21-slide presentation](submission/presentation/Career_Scores_EN.pptx), [original data](submission/data/raw/), [processed datasets](submission/results/03_preprocessing/), source code, results and figures. Run the English scripts from the `submission/` directory. The original Turkish project follows below.

# Öğrenci kariyer başarı skorunun tahmini

Bu proje bir öğrencinin akademik, teknik ve mesleki profili ile Türkçe mentor değerlendirmesinden 0–100 aralığındaki `career_success_score` değerini tahmin eder. Aynı Ridge regresyonunu ve aynı öğrencileri kullanarak asgari kodlamanın, alana özgü veri temizliğinin ve mentor yorumundan üretilen özelliklerin hataya etkisini ölçer. Bir satır bir öğrenci başvurusudur. Eğitimde 10.000 etiketli, testte 10.000 etiketsiz öğrenci vardır. [Kaggle yarışması](https://www.kaggle.com/competitions/datathon-2026) · [Veri dosyalarının sabit sürümü](https://github.com/enginakts/Datahon-2026/tree/97c132603557eb487d059fc43aa2cd1230bde4c5)

## Çalıştırma

Üç kaynak CSV'yi `data/raw/` altına yerleştirin. Okuyucu `train.csv`, `test.csv` veya `test_x.csv` ve `sample_submission.csv` dosyalarını arar. Başka bir veri klasörü için Anaconda Prompt'ta `set DATA_DIR=C:\verinin\bulundugu\klasor` komutunu kullanabilirsiniz. Yeni bir kurulumda proje kökünde `conda env create -f environment.yml` çalıştırın.

```bat
cd /d "%USERPROFILE%\OneDrive\Desktop\Kariyer-Analizi-Spyder"
conda activate kariyer-datathon
spyder --workdir . run_study.py
```

Spyder'da **F5** dosyanın tümünü, **Ctrl+Enter** imlecin bulunduğu hücreyi çalıştırır. Hücreleri baştan sırayla çalıştırın. **Variable Explorer** içinde `degisken_sozlugu` her tablonun açıklamasını ve boyutunu verir. Grafikler `plt.show()` ile görüntülenir. Konsolda görmek için **Inline** arka ucunu seçin ve **Plots → Mute inline plotting** seçeneğini kapatın.

Jupyter için aynı ortamda proje kökünden `jupyter notebook kariyer_analizi.ipynb` komutunu çalıştırın. Hücreleri **Shift+Enter** ile ilerletin. Tüm işlemleri konsoldan yeniden üretmek için aşağıdaki komutlar kullanılabilir.

```bat
python -m unittest discover -s tests -v
python run_study.py
python run_sensitivity.py
```

## Veriyi inceleme ve temizleme

Kaynak okuyucu sütunları, kimliklerin dolu ve benzersiz olmasını, veri kümelerinin farklı öğrenciler içermesini ve eğitim hedeflerinin tanımlı aralıkta olmasını denetler. `sayisal_ozet`, `eksik_yuzdeleri` ve `rol_yuzdeleri` üzerinden dağılımlar, eksik gözlemler ve kariyer rolleri incelenebilir. IQR sınırı dışındaki gözlemler işaretlenir. Yalnız sıra dışı görünmesi geçerli bir gözlemi silme gerekçesi sayılmaz. [Veri okuyucu](study/data.py) · [İnceleme ve grafikler](study/exploration.py)

Benzerlik örneğinde üç teknik puanı bilinen öğrenciler arasından 12 kişi seçilir. Aynı üç puanın eğitim ortalaması ve standart sapması kullanılarak z-puanları hesaplanır. Öklid uzaklığı farkların kareleri toplamının karekökünü, Manhattan uzaklığı ise mutlak farklar toplamını alır. Mentor yorumlarının TF–IDF vektörlerinden elde edilen kosinüs benzerliği bu teknik yakınlıklarla karşılaştırılır. Bu betimsel örnek öğrenci kimliklerini model girdisi yapmaz.

`veri_on_isleme_oncesi` ile `veri_on_isleme_sonrasi` aynı öğrencileri içerir. Bir öğrencinin doldurulan değerini izlemek için iki tabloda aynı `student_id` satırını açın. İkinci tabloda sayılar kişi, ay veya puan gibi özgün birimlerindedir. Standardizasyon, modele giriş sırasında yapılır. [Ön işleme kodu](study/preprocessing.py)

| Alan | Eksik gözlem nasıl tamamlanır? |
|---|---|
| GitHub yıldızı | Repo yoksa eksik ortalamaya 0 yazılır. Pozitif repo sayısında repo başına katsayı, bilinen kayıtlarda toplam yıldızın toplam repoya bölümüdür. Tamamlanan ortalama ile repo sayısı çarpılarak ayrı bir toplam yıldız tahmini üretilir. |
| Staj süresi | Staj yoksa eksik süre 0 aydır. Pozitif adet ve bilinen süreyle eğitimde hesaplanan toplam ay / toplam staj katsayısı eksik sürede adetle çarpılır. Sıfır staja rağmen kaydedilen pozitif süre saklanır ve çelişki işareti alır. |
| Açık kaynak katkısı | Repo adedi 0, 1–3, 4–9 veya 10+ grubuna atanır. Aynı gruptaki gözlenen katkı sayısı ortalanıp en yakın tamsayıya yuvarlanır. Bilgi yetersizse genel eğitim ortalaması kullanılır. |
| HR mülakat puanı | HR puanı gözlenen öğrencilerde iletişim, takım çalışması ve sunum puanlarıyla ayrı bir Ridge eğitilir. |
| LinkedIn profil puanı | CV kalitesi, iletişim puanı ve sertifika sayısından ikinci bir Ridge öğrenilir. İki yardımcı modelde eksik girdiler eğitim ortalamasıyla doldurulur ve çıktı 0–100'e kırpılır. |
| Diğer eksik sayılar | Eğitim medyanı kullanılır. Model girdilerinde eksiklik göstergeleri de bulunur. |

## Mentor yorumu ve rol özellikleri

1. **İfade sayımı.** Her yorum Türkçeye özgü `I → ı` ve `İ → i` dönüşümleriyle küçültülür. Elle yazılmış olumlu, eleştirel ve potansiyel ifade listeleri ayrı sayılır. Örneğin “güçlü” olumlu, “çalışması gerekiyor” eleştirel, “umut verici” potansiyel ifadesidir. “Ancak”ı eleştiri saymak sözlüğün bir varsayımıdır. “Güçlü değil” gibi övgüden hemen sonra gelen olumsuzluk, sayımı tersine çevirir.
2. **Puan ve oran.** `sentiment_score = positive_count − negative_count` ve `positive_ratio = positive_count / (positive_count + negative_count)`. Payda 0 olduğunda oran 0 olur. Potansiyel sayımı ayrı bir özelliktir. “Potansiyeli büyük” aynı anda övgü ve potansiyel olarak sayılabilir.
3. **TF–IDF ve terim seçimi.** Türkçe durak sözcükleri temizlenir. “Ancak” ve “değil” sözlükte kalabilir. Tek sözcükler ve komşu sözcük çiftleri çıkarılır. Eğitim katında en az üç belgede geçen terimlerin TF–IDF ağırlıkları hesaplanır. Terimler, o kattaki hedefle ilişkinin mutlak büyüklüğüne göre sıralanır ve en fazla 100'ü tutulur. Yüksek TF–IDF, terimin belirli bir yorumdaki ağırlığıdır. Yüksek hedef korelasyonu ise öğrenciler arasındaki ilişkidir. [Mentor sözlüğü ve terim seçimi](study/mentor.py)
4. **Rol ve beceri farkı.** Hedef role karşılık gelen sınav puanından genel kodlama puanı çıkarılır. Örneğin backend rolünde backend puanı 82 ve kodlama puanı 70 ise rol özelliği 12, diğer rollerde backend sütunu 0 olur. Sekiz rol için doğrudan eşleştirme kullanılır. İlk iki puanda eksik bulunan ilgili rol kaydına kat içi doldurma uygulanır. [Rol eşleştirmeleri](study/preprocessing.py)

`mentor_duygu_tablosu` özgün yorum ile beş sayısal duygu değişkenini yan yana gösterir. `sayisal_korelasyonlar` ve `mentor_terim_korelasyonlari` hedef ilişkisini etiketli eğitim verisinde incelemek içindir. Pozitif korelasyonun yönü yüksek skorlarla beraber görülmeyi, negatif korelasyonun yönü düşük skorlarla beraber görülmeyi ifade eder. Terim seçimi hedefle ilişkisine dayandığından seçilmiş terimlerin aynı öğrencilerdeki korelasyonları bağımsız doğrulama sayılmaz. [Korelasyon ve özellik deneyleri](study/mentor_analysis.py)

## Deney düzeni ve sonuçları okuma

Her eğitim öğrencisi beş turun birinde doğrulamaya girer. `KFold(n_splits=5, shuffle=True, random_state=42)` satırları karıştırır. Her turda aynı 8.000 öğrenci ile eğitim, aynı 2.000 öğrenci ile doğrulama yapılır. Medyan, katsayı, kategori listesi, standartlaştırma, terim sözlüğü, IDF ve hedefe bağlı terim seçimi yalnız o turun eğitim bölümünden öğrenilir. İki ana kolda Ridge cezası α=5'tir ve tahminler 0–100 aralığına kırpılır. [Model ve doğrulama kodu](study/experiments.py)

| Deney | Hangi soruyu cevaplar? | Güncel değerler |
|---|---|---|
| Asgari kodlama ve ön işleme | Aynı Ridge ile bütün işlemler birlikte hata ölçülerini nasıl değiştiriyor? İlk kol eksik sayılarda 0, kategorilerde one-hot, metinde temel sözcük TF–IDF kullanır. İkinci kol alan kurallarını, z-puanlarını, rol farklarını ve yeni NLP özelliklerini içerir. | `deney_ozeti`, `kat_sonuclari` |
| Mentor özellikleri | Eski TF–IDF, seçilen terimler, duygu sayımları ve rol özelliklerinin katkısı aynı katlarda nasıl değişiyor? | `nlp_deney_ozeti`, `nlp_kat_sonuclari` |
| Girdi grupları | Sadece eğitim ortalaması, sadece mentor, sadece öğrenci tablosu ve birleşik model ne kadar hata yapıyor? | `run_sensitivity.py` içinde `model_ozeti` ve `kat_disi_tahminler` |
| Hata incelemesi | Hangi roller ve skor aralıklarında mutlak hata artıyor? Her grupta kaç öğrenci var? | `grup_hatalari`, `en_buyuk_hatalar` |

MSE kare farkların ortalamasıdır. RMSE, aynı kattaki MSE'nin kareköküdür ve skor puanı cinsinden okunur. MAE ortalama mutlak farkı verir. R², hata kareleri toplamını hedefin o kattaki değişkenliğine göre değerlendirir. `sutun_agirliklari`, ilk doğrulama katında bir ham sütunun öğrenci sırasını karıştırınca MAE'nin ortalama kaç puan değiştiğini gösterir. Mentor metni karışınca ona bağlı duygu özellikleri de yeniden hesaplanır.

Ana deney iki kol arasından beş kat ortalama MSE’si düşük olanı tüm etiketli veriyle yeniden eğitir. `test_tahminleri` ve `results/04_experimental_comparison/submission.csv` aynı nihai tahminleri verir. Etiketsiz testte MSE hesaplanamaz. Güncel deney tabloları çalıştırma sırasında oluşur. [Ana deney ölçütleri](results/04_experimental_comparison/mean_metrics.csv) · [Mentor özelliklerinin katkısı](results/06_mentor_analysis/ablation_summary.csv) · [Ek deney kat ölçütleri](results/05_additional_experiments/ablation_metrics.csv)

## Ders anlatımı

Ödev için kaynak kodu, yöntem kararlarını ve hangi tabloyu açabileceğinizi birlikte izleyebilirsiniz. [Proje incelemesi](rapor/proje-incelemesi.md) · [Sayfa sayfa anlatım planı](rapor/sunum-sayfa-plani.md)

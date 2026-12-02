# Iris Veri Seti Üzerinde PCA ve AOP ile İzleme

Bu proje, Iris veri setine **Temel Bileşenler Analizi (PCA)** uygular. PCA, NumPy ile sıfırdan yazılmıştır ve scikit-learn ile doğrulanmıştır. Tüm adımlar **Aspect Oriented Programming (AOP)** yaklaşımıyla zamanlanır, loglanır, doğrulanır ve ölçülür.

**Grup üyeleri:**  
Bekir Berk Kahveci  Öğr.No: 1250505011  
Berat Abdullah Mumcu  Öğr.No: 1250505015  
Halil Kerem Güler Öğr.No: 1250505045  

## Özellikler

- Iris veri setinin yüklenmesi, tanıtılması ve Z-score ön işlemesi
- Elle PCA: kovaryans matrisi, özdeğer ayrışımı, bileşen seçimi, izdüşüm
- Görselleştirme: PCA dağılım grafiği, scree plot, bileşen yükleri
- AOP aspect'leri: zamanlama, loglama, veri doğrulama, hata yönetimi, performans metrikleri

## Proje Yapısı

| Dosya | Açıklama |
|---|---|
| `pipeline.py` | İş mantığı (yükleme, PCA, grafik). Log veya zamanlama kodu içermez. |
| `aspects.py` | Aspect'ler (dekoratörler), `weave` fonksiyonu ve metrik kaydı |
| `main.py` | Çalıştırma, hata senaryoları ve metrik raporu |
| `outputs/` | Grafikler, `pipeline.log`, `metrics.json`, `pca_result.csv` |

## Kurulum ve Çalıştırma

```bash
pip install -r requirements.txt
python main.py
```

## AOP Tasarımı

| Aspect | Görevi |
|---|---|
| `error_aspect` | Hataları yakalar, loglar ve `PipelineError` ile sarmalar |
| `logging_aspect` | Metod giriş ve çıkışını loglar |
| `timing_aspect` | Çalışma süresini ms cinsinden ölçer |
| `metrics_aspect` | Çağrı sayısı, hata sayısı, ortalama/min/max süre ve tepe bellek |
| `validation_aspect` | NaN, Inf, boş ve sayısal olmayan veriyi reddeder |

`weave(cls, pointcut, aspects)` fonksiyonu, adı bir desene uyan metodlara (örn. `fit_*`) aspect'leri dışarıdan ekler. Aspect'ler dıştan içe şu sırayla çalışır: hata yönetimi, log, süre, metrik, doğrulama.

## PCA Adımları

1. Veriyi standardize et: `Z = (X - μ) / σ`
2. Kovaryans matrisini hesapla: `C = cov(Z)`
3. Özdeğer ve özvektörleri bul: `C v = λ v`
4. Özdeğerleri büyükten küçüğe sırala ve ilk k özvektörü seç
5. Veriyi izdüşür: `Y = Z · W`

## Sonuçlar

| Bileşen | Özdeğer | Açıklanan Varyans |
|---|---|---|
| PC1 | 2.918 | %72.96 |
| PC2 | 0.914 | %22.85 |
| PC3 | 0.147 | %3.67 |
| PC4 | 0.021 | %0.52 |

İlk iki bileşen toplam varyansın yaklaşık **%95.8**'ini açıklar. Elle yazılan PCA, scikit-learn sonuçlarıyla birebir uyumludur.

![PCA](outputs/pca_scatter.png)
![Scree](outputs/scree_plot.png)
![Loadings](outputs/loadings.png)

## Hata Yönetimi Gösterimi

`main.py` iki hata senaryosunu çalıştırır: NaN içeren veri ve geçersiz `n_components`. Her ikisi de loglanır ve program çökmeden devam eder.

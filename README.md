# Meyve Fotoğrafından Raf Ömrü Analizi
**Fruit Shelf Life Estimation from Photos**

---

## Türkçe

Meyve fotoğrafından meyve türünü ve olgunluk durumunu tespit eden, kalan raf ömrünü tahmin eden derin öğrenme tabanlı iki aşamalı bir sistem. Transfer learning yöntemiyle EfficientNetB0 ve MobileNetV2 mimarileri kullanılmıştır.

> **Akademik Not:** Bu proje, İstanbul Arel Üniversitesi Mühendislik Fakültesi'nde verilen **LBLM368 – Derin Öğrenme ve Sınıflandırma Teknikleri** dersi kapsamında **araştırma ve eğitim amaçlı** geliştirilmiştir. Üretim ortamında kullanım için tasarlanmamıştır.

### Proje Hakkında

- **Kurum:** İstanbul Arel Üniversitesi, Mühendislik Fakültesi
- **Ders:** LBLM368 – Derin Öğrenme ve Sınıflandırma Teknikleri
- **Amaç:** Araştırma ve eğitim
- **Veri Seti:** [Fruits Ripeness Classification Dataset – Kaggle](https://www.kaggle.com/datasets/asadullahprl/fruits-ripeness-classification-dataset)

### Nasıl Çalışır?

1. **Aşama 1 – Meyve Tespiti:** EfficientNetB0 fotoğraftaki meyveyi 5 kategoriden birine sınıflandırır.
2. **Aşama 2 – Olgunluk Sınıflandırması:** Her meyve için ayrı eğitilmiş MobileNetV2 modeli, meyveyi `unripe`, `ripe` veya `overripe` olarak sınıflandırır.
3. **Raf Ömrü Tahmini:** Softmax olasılıkları ile her olgunluk sınıfı için önceden tanımlanmış ömür değerlerinin ağırlıklı ortalaması alınarak kalan gün hesaplanır (`L = Σ(P_i × D_i)`).

### Sistem Mimarisi

```
Fotoğraf → [Aşama 1: Meyve Türü Tespiti] → [Aşama 2: Olgunluk Sınıflandırması] → Raf Ömrü Tahmini
             EfficientNetB0 (5 sınıf)          MobileNetV2 (3 sınıf / meyve)        Ağırlıklı Ortalama
```

Desteklenen meyveler: **Elma · Muz · Mango · Portakal · Domates**  
Olgunluk sınıfları: **Unripe (Ham) · Ripe (Olgun) · Overripe (Aşırı Olgun)**

### Model Performansı

**Aşama 1 — Meyve Türü Sınıflandırması (EfficientNetB0)**

| Meyve   | Precision | Recall | F1-Score | Test Sayısı |
|---------|-----------|--------|----------|-------------|
| Apple   | 0.49      | 0.64   | 0.55     | 36          |
| Banana  | 0.78      | 0.94   | 0.85     | 49          |
| Mango   | 0.69      | 0.23   | 0.34     | 40          |
| Orange  | 0.61      | 0.54   | 0.57     | 26          |
| Tomato  | 0.68      | 0.90   | 0.78     | 29          |
| **Genel Doğruluk** | | | **%66** | **180** |

**Aşama 2 — Olgunluk Sınıflandırması (MobileNetV2, meyve başına)**

| Meyve   | Test Doğruluğu | Eğitim Seti | Test Seti |
|---------|----------------|-------------|-----------|
| Apple   | ~%97           | 808 görsel  | 36 görsel |
| Tomato  | %100           | 664 görsel  | 29 görsel |

### Kurulum ve Çalıştırma

```bash
# 1. Bağımlılıkları kur
pip install -r requirements.txt

# 2. Web arayüzünü başlat
python -m streamlit run app.py
```

> **Not:** Model dosyaları (`models/*.h5`, toplam ~215 MB) büyük boyut nedeniyle Git LFS veya harici depolama gerektirebilir.

### Klasör Yapısı

```
derin/
├── app.py                    → Streamlit web arayüzü
├── notebooks/
│   ├── 01_train_fruit_classifier.ipynb   → Aşama 1: Meyve türü modeli (EfficientNetB0)
│   ├── 02_train_apple_state.ipynb        → Aşama 2: Elma olgunluk modeli
│   ├── 03_train_banana_state.ipynb       → Aşama 2: Muz olgunluk modeli
│   ├── 04_train_mango_state.ipynb        → Aşama 2: Mango olgunluk modeli
│   ├── 05_train_orange_state.ipynb       → Aşama 2: Portakal olgunluk modeli
│   ├── 06_train_tomato_state.ipynb       → Aşama 2: Domates olgunluk modeli
│   └── 07_inference_pipeline.ipynb       → İki aşamalı tahmin demo
├── data/
│   ├── raw/veriseti.xlsx                 → Ham kaynak veri
│   ├── samples/                          → Örnek test görselleri
│   ├── train_apple/ … train_tomato/      → Eğitim setleri
│   └── test_apple/  … test_tomato/       → Test setleri
└── models/
    ├── model_fruit_main.h5               → Aşama 1 modeli
    └── model_{fruit}_state.h5 (×5)       → Aşama 2 modelleri
```

---

## English

> **Academic Note:** This project was developed for **research and educational purposes** as part of the *LBLM368 – Deep Learning and Classification Techniques* course at Istanbul Arel University, Faculty of Engineering. It is not intended for production use.

A two-stage deep learning system that identifies fruit type and ripeness from a photo, then estimates remaining shelf life using a weighted probability regression.

### How It Works

1. **Stage 1 – Fruit Detection:** EfficientNetB0 classifies the fruit into one of 5 categories.
2. **Stage 2 – Ripeness Classification:** A dedicated MobileNetV2 model (one per fruit) classifies the fruit into `unripe`, `ripe`, or `overripe`.
3. **Shelf Life Estimation:** Remaining days are computed as a weighted average of the softmax probabilities and predefined lifetime values per ripeness class (formula: `L = Σ(P_i × D_i)`).

### Quick Start

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

### Dataset

[Fruits Ripeness Classification Dataset](https://www.kaggle.com/datasets/asadullahprl/fruits-ripeness-classification-dataset) — 4,434 training / 183 test images (300×300 px, resized to 224×224 for training).

### Tech Stack

`TensorFlow / Keras` · `EfficientNetB0` · `MobileNetV2` · `Transfer Learning` · `Streamlit` · `scikit-learn` · `pandas`

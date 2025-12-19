import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import pandas as pd
import os
from PIL import Image

# =================================================================
# 1. KONFİGÜRASYON VE SABİTLER
# =================================================================

BASE_DATA_PATH = './finaldata/' 
IMAGE_SIZE = (224, 224) 

# --- Model Yolları ---
FRUIT_MODEL_PATH = os.path.join(BASE_DATA_PATH, 'model_fruit_main.h5')
STATE_MODEL_PATHS = {
    'apple': os.path.join(BASE_DATA_PATH, 'model_apple_state.h5'),
    'banana': os.path.join(BASE_DATA_PATH, 'model_banana_state.h5'),
    'mango': os.path.join(BASE_DATA_PATH, 'model_mango_state.h5'),
    'orange': os.path.join(BASE_DATA_PATH, 'model_orange_state.h5'),
    'tomato': os.path.join(BASE_DATA_PATH, 'model_tomato_state.h5'),
}

# --- Sınıflandırma ve Ömür Haritaları ---
FRUIT_NAMES = ['apple', 'banana', 'mango', 'orange', 'tomato'] 
STATE_ORDER = ['overripe', 'ripe', 'unripe'] 

# Marketten alınan ve normal şartlarda evde saklanan meyveler için
# tahmini kalan ömür haritası (Gün cinsinden)
LIFETIME_MAPS = {
    'apple': {'unripe': 10.0,'ripe': 5.0,'overripe': 1.0},
    'banana': {'unripe': 10.0,'ripe': 6.0,'overripe': 1.0},
    'mango': {'unripe': 8.0,'ripe': 4.0,'overripe': 1.0},
    'orange': {'unripe': 14.0,'ripe': 10.0,'overripe': 3.0},
    'tomato': {'unripe': 12.0,'ripe': 4.0,'overripe': 2.0}
}

# Modelleri önbellekte tutmak için (Streamlit'te tekrar yüklemeyi önler)-
@st.cache_resource
def load_all_models():
    """Tüm modelleri yükler ve önbelleğe alır."""
    models = {}
    
    # Ana Meyve Modelini Yükle
    models['fruit_main'] = load_model(FRUIT_MODEL_PATH)
    
    # Durum Modellerini Yükle
    for fruit, path in STATE_MODEL_PATHS.items():
        try:
            models[f'{fruit}_state'] = load_model(path)
        except Exception as e:
            st.error(f"❌ {fruit.upper()} Durum Modeli yüklenemedi: {e}")
            
    return models

# =================================================================
# 2. YARDIMCI VE TAHMİN FONKSİYONLARI
# =================================================================

def prepare_image_for_prediction(img):
    """Görüntüyü boyutlandırır, RGB'ye dönüştürür ve modele uygun formata getirir."""
    
    # Görüntüyü boyutlandır
    img = img.resize(IMAGE_SIZE)
    
    # >>> KRİTİK ÇÖZÜM: RGBA ise RGB'ye dönüştür <<<
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    return np.expand_dims(img_array, axis=0)

def calculate_shelf_life(probabilities, lifetime_map, state_order):
    """Sınıf olasılıklarına göre tahmini kalan ömrü (ağırlıklı ortalama) hesaplar."""
    predicted_lifetime = 0.0
    for i, state in enumerate(state_order):
        lifetime = lifetime_map.get(state, 0) 
        probability = probabilities[i]
        predicted_lifetime += probability * lifetime
    return predicted_lifetime

def run_prediction_pipeline(img_file, models):
    """İki aşamalı tahmin sürecini yönetir."""
    
    img = Image.open(img_file)
    prepared_image = prepare_image_for_prediction(img)

    # 1. Aşama: Meyve Türü Tespiti
    fruit_model = models['fruit_main']
    fruit_predictions = fruit_model.predict(prepared_image, verbose=0)
    fruit_probs = fruit_predictions[0]
    
    predicted_fruit_index = np.argmax(fruit_probs)
    predicted_fruit = FRUIT_NAMES[predicted_fruit_index]
    fruit_confidence = fruit_probs[predicted_fruit_index] * 100

    st.subheader(f"1. Aşama Sonucu: Tespit Edilen Meyve")
    st.info(f"Meyve: **{predicted_fruit.upper()}** (Güven: {fruit_confidence:.2f}%)")

    # Kontrol: Durum modeli mevcut mu?
    state_model_name = f'{predicted_fruit}_state'
    if state_model_name not in models:
        st.warning(f"Durum Modeli ({predicted_fruit}) bulunamadı. Ömür tahmini yapılamıyor.")
        return

    # 2. Aşama: Durum ve Ömür Tahmini
    state_model = models[state_model_name]
    state_predictions = state_model.predict(prepared_image, verbose=0)
    state_probs = state_predictions[0]

    # Ömür Analizi
    lifetime_map = LIFETIME_MAPS.get(predicted_fruit)
    predicted_lifetime = calculate_shelf_life(state_probs, lifetime_map, STATE_ORDER)

    # Sonuçları Sunma
    st.subheader(f"2. Aşama Sonucu: {predicted_fruit.capitalize()} Durum ve Ömür Analizi")

    state_df = pd.DataFrame({
        'Durum': STATE_ORDER,
        'Olasılık (%)': state_probs * 100
    }).sort_values(by='Olasılık (%)', ascending=False)
    
    st.table(state_df.round(2))

    st.success(f"## ⏳ Tahmini Kalan Ömür: {predicted_lifetime:.2f} GÜN")

# =================================================================
# 3. STREAMLIT ARABİRİMİ 
# =================================================================

# Sayfa Genişliğini ve Başlığını Ayarla
# layout="centered" kullanarak içeriği ortalarız
st.set_page_config(page_title="Meyve Ömür Tahmin Sistemi", layout="centered") 

st.title("🍏🍇 Meyve Kalitesi ve Ömür Tahmin Sistemi")
st.markdown("Eğitilmiş yapay zeka modelleri ile yüklediğiniz meyvenin türünü tespit eder ve olgunluk durumuna göre kalan tahmini ömrünü hesaplar.")

# Modelleri Yükle (Önbellekten)
models = load_all_models()

# --- Ana İçerik Alanı ---
# Genişlik ayarı: Sol ve sağ boşluklar için 1'lik kolonlar kullanıldı.
# Ana içerik için 8'lik kolon kullanıldı. (1 + 8 + 1 = 10 birim)
col_left, col_center, col_right = st.columns([1, 8, 1])

with col_center:
    # 3.1. Yükleme Alanı
    uploaded_file = st.file_uploader(
        "Lütfen bir meyve görseli yükleyin (JPG/PNG)", 
        type=['jpg', 'jpeg', 'png']
    )

    if uploaded_file is not None:
        
        # Görüntüyü daha küçük bir genişlikte göster
        st.image(uploaded_file, caption='Yüklenen Görüntü', width=300) 
        
        # 3.2. Analiz Butonu
        if st.button("Analizi Başlat"):
            with st.spinner("Analiz ediliyor... (İki Aşamalı Model Çalışıyor)"):
                
                # Tahmin Fonksiyonunu Çalıştır
                run_prediction_pipeline(uploaded_file, models)
            
st.markdown("---")
st.caption("Sistem, önce EfficientNetB0 ile meyve türünü, ardından MobileNetV2 ile duruma özel ömrü tahmin eder.")

# python -m streamlit run app.py
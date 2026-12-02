import streamlit as st
import pandas as pd
import joblib

# Sayfa yapılandırması
st.set_page_config(
    page_title="Müşteri Kaybı (Churn) Tahmini",
    page_icon="📊",
    layout="centered"
)

# Eğitilmiş modeli önbelleğe alarak yükle
@st.cache_resource
def load_model():
    return joblib.load("churn_model.pkl")

model = load_model()

# Başlık ve açıklama
st.title("📊 Müşteri Kaybı (Churn) Tahmin Sistemi")
st.markdown(
    "Müşterinin abonelik ve fatura bilgilerini girerek **abonelikten ayrılma (churn) riskini** "
    "XGBoost makine öğrenmesi modeliyle anlık olarak tahmin edin."
)
st.divider()

# Türkçe arayüz -> Modelin beklediği İngilizce değer eşleştirmeleri
contract_map = {
    "Aylık (Taahhütsüz)": "Month-to-month",
    "1 Yıllık Taahhüt": "One year",
    "2 Yıllık Taahhüt": "Two year",
}

internet_map = {
    "Fiber Optik": "Fiber optic",
    "DSL": "DSL",
    "İnternet Hizmeti Yok": "No",
}

yes_no_map = {
    "Evet": "Yes",
    "Hayır": "No",
}

payment_map = {
    "Elektronik Çek": "Electronic check",
    "Posta ile Çek": "Mailed check",
    "Otomatik Banka Transferi": "Bank transfer (automatic)",
    "Otomatik Kredi Kartı": "Credit card (automatic)",
}

# Kullanıcı girişlerini iki sütuna bölerek düzenli göster
col1, col2 = st.columns(2)

with col1:
    tenure = st.slider(
        "Abonelik Süresi (Ay)",
        min_value=1,
        max_value=72,
        value=12,
        help="Müşterinin şirkette kaldığı toplam ay sayısı"
    )
    monthly_charges = st.number_input(
        "Aylık Fatura Tutarı ($)",
        min_value=18.0,
        max_value=150.0,
        value=70.0,
        step=1.0
    )
    # Varsayılan toplam tutarı abonelik süresi x aylık fatura olarak öner
    default_total = round(tenure * monthly_charges, 2)
    total_charges = st.number_input(
        "Toplam Ödenen Tutar ($)",
        min_value=0.0,
        max_value=10000.0,
        value=float(default_total),
        step=10.0
    )
    payment_tr = st.selectbox("Ödeme Yöntemi", list(payment_map.keys()))

with col2:
    contract_tr = st.selectbox("Sözleşme Türü", list(contract_map.keys()))
    internet_tr = st.selectbox("İnternet Altyapısı", list(internet_map.keys()))

    # İnternet hizmeti yoksa güvenlik ve teknik destek otomatik ayarlanır
    if internet_map[internet_tr] == "No":
        st.info("İnternet hizmeti olmadığı için Güvenlik ve Teknik Destek otomatik 'Yok' sayılacaktır.")
        online_security_val = "No internet service"
        tech_support_val = "No internet service"
    else:
        security_tr = st.selectbox("Çevrimiçi Güvenlik Paketi", list(yes_no_map.keys()))
        support_tr = st.selectbox("Teknik Destek Paketi", list(yes_no_map.keys()))
        online_security_val = yes_no_map[security_tr]
        tech_support_val = yes_no_map[support_tr]

st.divider()

# Tahmin Butonu
if st.button("🔍 Ayrılma Riskini Hesapla", use_container_width=True, type="primary"):
    # Eğitimdeki sütun sırası ve isimleriyle birebir aynı DataFrame oluştur
    input_df = pd.DataFrame([{
        "tenure": tenure,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "Contract": contract_map[contract_tr],
        "InternetService": internet_map[internet_tr],
        "OnlineSecurity": online_security_val,
        "TechSupport": tech_support_val,
        "PaymentMethod": payment_map[payment_tr],
    }])

    # Olasılık tahmini (Sınıf 1 = Ayrılma ihtimali)
    churn_prob = float(model.predict_proba(input_df)[0][1])
    risk_percent = churn_prob * 100

    st.subheader("Tahmin Sonucu")
    st.metric(label="Müşteri Kaybı (Churn) Olasılığı", value=f"%{risk_percent:.1f}")
    st.progress(min(max(churn_prob, 0.0), 1.0))

    # Risk seviyesine göre aksiyon önerisi
    if risk_percent >= 60:
        st.error(
            "**Yüksek Risk:** Bu müşterinin aboneliğini iptal etme olasılığı yüksek. "
            "Uzun dönemli taahhüt indirimi veya ücretsiz ek destek paketi teklif edilebilir."
        )
    elif risk_percent >= 35:
        st.warning(
            "**Orta Risk:** Müşteri kararsız bölgede. Memnuniyet anketi veya sadakat kampanyası ile elde tutulabilir."
        )
    else:
        st.success(
            "**Düşük Risk:** Müşterinin aboneliğine devam etme eğilimi yüksek görünüyor."
        )
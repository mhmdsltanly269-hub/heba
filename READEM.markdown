# 🛡️ Ransomware Detection System

## نظام ذكي لاكتشاف هجمات الفدية

### البيانات
- **المصدر:** RansomwareAp2024 Dataset (Kaggle)
- **نوع البيانات:** حقيقية 100%
- **الميزات:** 8 ميزات سلوكية

### الميزات المستخدمة
1. avg_time_between_events
2. std_time_between_events
3. events_per_minute_mean
4. events_per_minute_std
5. api_call_rate
6. api_call_variance
7. api_calls_entropy
8. crypto_api_count

### النماذج
- Random Forest
- XGBoost
- Ensemble (دمج النموذجين)

### النتائج
- دقة النموذج المدمج: 99.9%
- تم اكتشاف هجوم فدية في العينة الحقيقية
- المؤشرات الحرجة: std=0, entropy=7.91, variance=4845

### التشغيل
```bash
pip install -r requirements.txt
streamlit run app.py
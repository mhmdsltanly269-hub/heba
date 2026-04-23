import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')
import hashlib
from scipy import stats
import math
from sklearn.preprocessing import StandardScaler
import pickle
import os
from google.colab import drive
from google.colab import files
import json

# تشغيل Google Drive
drive.mount('/content/drive')

class BehavioralFeatureExtractor:
    """
    فئة لاستخراج الميزات السلوكية من سجلات Azure
    """
    
    def __init__(self, output_path="/content/drive/MyDrive/ransomware_research"):
        self.output_path = output_path
        self.feature_names = []
        
        # إنشاء مجلدات إذا لم تكن موجودة
        os.makedirs(output_path, exist_ok=True)
        os.makedirs(f"{output_path}/processed_data", exist_ok=True)
        os.makedirs(f"{output_path}/models", exist_ok=True)
        os.makedirs(f"{output_path}/features", exist_ok=True)
    
    def load_csv_files(self, system_log_path, network_log_path, file_log_path):
        """
        تحميل ملفات CSV الثلاثة
        """
        print("📥 جاري تحميل ملفات CSV...")
        
        # تحميل ملفات CSV
        self.system_logs = pd.read_csv(system_log_path)
        self.network_logs = pd.read_csv(network_log_path) 
        self.file_logs = pd.read_csv(file_log_path)
        
        print(f"✓ سجل النظام: {len(self.system_logs)} سطر")
        print(f"✓ سجل الشبكة: {len(self.network_logs)} سطر")
        print(f"✓ سجل الملفات: {len(self.file_logs)} سطر")
        
        return self.system_logs, self.network_logs, self.file_logs
    
    def preprocess_data(self):
        """
        تنظيف البيانات الأساسية
        """
        print("🧹 جاري تنظيف البيانات...")
        
        # معالجة التواريخ
        for df in [self.system_logs, self.network_logs, self.file_logs]:
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # إزالة القيم الفارغة
        self.system_logs = self.system_logs.dropna(subset=['process_id', 'event_type'])
        self.network_logs = self.network_logs.dropna(subset=['src_ip', 'dst_ip', 'bytes_sent'])
        self.file_logs = self.file_logs.dropna(subset=['file_path', 'operation_type'])
        
        print("✓ تم تنظيف البيانات")
        return True
    
    def extract_system_features(self):
        """
        استخراج ميزات سجل النظام
        """
        print("🔧 جاري استخراج ميزات النظام...")
        
        system_features = {}
        
        # 1. معدل استدعاءات API لكل عملية
        api_calls_per_process = self.system_logs[self.system_logs['event_type'].str.contains('API', na=False)].groupby('process_id').size()
        system_features['api_call_rate'] = api_calls_per_process.mean() if not api_calls_per_process.empty else 0
        system_features['api_call_variance'] = api_calls_per_process.var() if not api_calls_per_process.empty else 0
        
        # 2. تكرار تكوين العملية (علامة على الفدية)
        process_tree_depth = {}
        if 'parent_pid' in self.system_logs.columns and 'process_id' in self.system_logs.columns:
            for _, row in self.system_logs.iterrows():
                pid = row['process_id']
                parent_pid = row['parent_pid']
                if pid not in process_tree_depth:
                    process_tree_depth[pid] = 0
                if parent_pid in process_tree_depth:
                    process_tree_depth[pid] = process_tree_depth[parent_pid] + 1
        
        system_features['avg_process_tree_depth'] = np.mean(list(process_tree_depth.values())) if process_tree_depth else 0
        system_features['max_process_tree_depth'] = np.max(list(process_tree_depth.values())) if process_tree_depth else 0
        
        # 3. تسلسل استدعاءات API المشبوهة
        crypto_keywords = ['crypto', 'encrypt', 'decrypt', 'aes', 'rsa', 'cryptographic']
        crypto_api_calls = self.system_logs[self.system_logs['event_details'].astype(str).str.lower().str.contains('|'.join(crypto_keywords), na=False)]
        system_features['crypto_api_count'] = len(crypto_api_calls)
        system_features['crypto_api_ratio'] = len(crypto_api_calls) / len(self.system_logs) if len(self.system_logs) > 0 else 0
        
        # 4. تكرار العمليات
        process_spawn_rate = self.system_logs[self.system_logs['event_type'] == 'PROCESS_CREATE'].groupby('timestamp').size()
        system_features['process_spawn_rate_mean'] = process_spawn_rate.mean() if not process_spawn_rate.empty else 0
        system_features['process_spawn_rate_std'] = process_spawn_rate.std() if not process_spawn_rate.empty else 0
        
        # 5. تصعيد الصلاحيات
        privilege_events = self.system_logs[self.system_logs['event_type'].str.contains('PRIVILEGE|ADMIN|ROOT', na=False)]
        system_features['privilege_escalation_count'] = len(privilege_events)
        
        self.system_features = system_features
        print(f"✓ تم استخراج {len(system_features)} ميزة للنظام")
        return system_features
    
    def extract_network_features(self):
        """
        استخراج ميزات سجل الشبكة
        """
        print("🌐 جاري استخراج ميزات الشبكة...")
        
        network_features = {}
        
        # 1. معدل نقل البيانات (مؤشر على تشفير الملفات)
        if 'bytes_sent' in self.network_logs.columns:
            network_features['bytes_sent_total'] = self.network_logs['bytes_sent'].sum()
            network_features['bytes_sent_mean'] = self.network_logs['bytes_sent'].mean()
            network_features['bytes_sent_std'] = self.network_logs['bytes_sent'].std()
            
            # معدل نقل البيانات في نافذة زمنية
            self.network_logs['timestamp'] = pd.to_datetime(self.network_logs['timestamp'])
            self.network_logs['time_window'] = self.network_logs['timestamp'].dt.floor('10s')
            bytes_per_window = self.network_logs.groupby('time_window')['bytes_sent'].sum()
            network_features['bytes_per_window_mean'] = bytes_per_window.mean() if not bytes_per_window.empty else 0
            network_features['bytes_per_window_std'] = bytes_per_window.std() if not bytes_per_window.empty else 0
        
        # 2. اتصالات خارجية غير عادية
        internal_ips = ['10.', '192.168.', '172.16.', '172.17.', '172.18.', '172.19.', 
                       '172.20.', '172.21.', '172.22.', '172.23.', '172.24.', 
                       '172.25.', '172.26.', '172.27.', '172.28.', '172.29.', 
                       '172.30.', '172.31.', '127.0.0.1']
        
        def is_external(ip):
            if isinstance(ip, str):
                return not any(ip.startswith(prefix) for prefix in internal_ips)
            return False
        
        self.network_logs['is_external'] = self.network_logs['dst_ip'].apply(is_external)
        external_connections = self.network_logs[self.network_logs['is_external'] == True]
        
        network_features['external_connections_count'] = len(external_connections)
        network_features['external_connections_ratio'] = len(external_connections) / len(self.network_logs) if len(self.network_logs) > 0 else 0
        
        # 3. اتصالات إلى منافذ مشبوهة
        suspicious_ports = [445, 3389, 22, 23, 1433, 3306, 5432, 27017]  # SMB, RDP, SSH, SQL, etc.
        suspicious_conns = self.network_logs[self.network_logs['dst_port'].isin(suspicious_ports)]
        network_features['suspicious_port_connections'] = len(suspicious_conns)
        
        # 4. تكرار الاتصالات
        unique_connections = self.network_logs.groupby(['src_ip', 'dst_ip', 'dst_port']).size()
        network_features['unique_connections_count'] = len(unique_connections)
        network_features['connections_per_session_mean'] = unique_connections.mean() if not unique_connections.empty else 0
        
        self.network_features = network_features
        print(f"✓ تم استخراج {len(network_features)} ميزة للشبكة")
        return network_features
    
    def extract_file_features(self):
        """
        استخراج ميزات سجل الملفات
        """
        print("📁 جاري استخراج ميزات الملفات...")
        
        file_features = {}
        
        # 1. معدل عمليات الملفات
        file_ops_per_sec = self.file_logs.groupby(pd.Grouper(key='timestamp', freq='1s')).size()
        file_features['file_ops_rate_mean'] = file_ops_per_sec.mean() if not file_ops_per_sec.empty else 0
        file_features['file_ops_rate_std'] = file_ops_per_sec.std() if not file_ops_per_sec.empty else 0
        
        # 2. نسبة عمليات الكتابة إلى القراءة
        write_ops = self.file_logs[self.file_logs['operation_type'] == 'WRITE']
        read_ops = self.file_logs[self.file_logs['operation_type'] == 'READ']
        file_features['write_read_ratio'] = len(write_ops) / len(read_ops) if len(read_ops) > 0 else 0
        
        # 3. تغييرات أذونات الملفات
        if 'permission_change' in self.file_logs.columns:
            perm_changes = self.file_logs[self.file_logs['permission_change'] == True]
            file_features['permission_changes_count'] = len(perm_changes)
        
        # 4. تكرار الوصول إلى امتدادات الملفات
        file_extensions = self.file_logs['file_path'].str.extract(r'\.([a-zA-Z0-9]+)$', expand=False)
        extension_counts = file_extensions.value_counts()
        
        # ملفات مهمة تستهدفها برامج الفدية
        critical_extensions = ['doc', 'docx', 'xls', 'xlsx', 'pdf', 'jpg', 'png', 
                              'mp4', 'zip', 'rar', 'db', 'sql', 'mdb', 'psd']
        critical_file_access = file_extensions.isin(critical_extensions).sum()
        file_features['critical_file_access_count'] = critical_file_access
        file_features['critical_file_access_ratio'] = critical_file_access / len(self.file_logs) if len(self.file_logs) > 0 else 0
        
        # 5. معدل تغيير الملفات (entropy estimation)
        if 'file_size' in self.file_logs.columns:
            file_size_changes = self.file_logs.groupby('file_path')['file_size'].std()
            file_features['file_size_change_entropy'] = file_size_changes.mean() if not file_size_changes.empty else 0
        
        self.file_features = file_features
        print(f"✓ تم استخراج {len(file_features)} ميزة للملفات")
        return file_features
    
    def calculate_entropy_features(self):
        """
        حساب الإنتروبيا (مؤشر مهم على التشفير)
        """
        print("📊 جاري حساب الإنتروبيا...")
        
        entropy_features = {}
        
        # إنتروبيا عمليات الملفات
        if hasattr(self, 'file_logs'):
            file_ops_sequence = self.file_logs['operation_type'].astype(str).values
            
            # حساب إنتروبيا شانون
            from collections import Counter
            if len(file_ops_sequence) > 0:
                counts = Counter(file_ops_sequence)
                probabilities = [count / len(file_ops_sequence) for count in counts.values()]
                entropy = -sum(p * math.log2(p) for p in probabilities if p > 0)
                entropy_features['file_operations_entropy'] = entropy
        
        # إنتروبيا استدعاءات API
        if hasattr(self, 'system_logs'):
            api_sequence = self.system_logs['event_type'].astype(str).values
            if len(api_sequence) > 0:
                counts = Counter(api_sequence)
                probabilities = [count / len(api_sequence) for count in counts.values()]
                entropy = -sum(p * math.log2(p) for p in probabilities if p > 0)
                entropy_features['api_calls_entropy'] = entropy
        
        self.entropy_features = entropy_features
        print(f"✓ تم حساب {len(entropy_features)} ميزة إنتروبيا")
        return entropy_features
    
    def extract_temporal_features(self):
        """
        استخراج الميزات الزمنية
        """
        print("⏰ جاري استخراج الميزات الزمنية...")
        
        temporal_features = {}
        
        # جمع جميع السجلات معاً للتحليل الزمني
        all_logs = []
        
        # إضافة الطابع الزمني من سجل النظام
        if hasattr(self, 'system_logs') and 'timestamp' in self.system_logs.columns:
            system_events = self.system_logs[['timestamp', 'event_type']].copy()
            system_events['source'] = 'system'
            all_logs.append(system_events)
        
        # إضافة الطابع الزمني من سجل الملفات
        if hasattr(self, 'file_logs') and 'timestamp' in self.file_logs.columns:
            file_events = self.file_logs[['timestamp', 'operation_type']].copy()
            file_events['source'] = 'file'
            file_events.rename(columns={'operation_type': 'event_type'}, inplace=True)
            all_logs.append(file_events)
        
        if all_logs:
            # دمج جميع السجلات
            combined_logs = pd.concat(all_logs, ignore_index=True)
            combined_logs['timestamp'] = pd.to_datetime(combined_logs['timestamp'])
            combined_logs = combined_logs.sort_values('timestamp')
            
            # حساب الفواصل الزمنية بين الأحداث
            if len(combined_logs) > 1:
                time_diffs = combined_logs['timestamp'].diff().dt.total_seconds()
                temporal_features['avg_time_between_events'] = time_diffs.mean()
                temporal_features['std_time_between_events'] = time_diffs.std()
                temporal_features['min_time_between_events'] = time_diffs.min()
                temporal_features['max_time_between_events'] = time_diffs.max()
            
            # حساب معدل الأحداث في نافذة زمنية
            combined_logs['minute_window'] = combined_logs['timestamp'].dt.floor('1min')
            events_per_minute = combined_logs.groupby('minute_window').size()
            temporal_features['events_per_minute_mean'] = events_per_minute.mean() if not events_per_minute.empty else 0
            temporal_features['events_per_minute_std'] = events_per_minute.std() if not events_per_minute.empty else 0
        
        self.temporal_features = temporal_features
        print(f"✓ تم استخراج {len(temporal_features)} ميزة زمنية")
        return temporal_features
    
    def combine_all_features(self, label=0):
        """
        دمج جميع الميزات في متجه ميزات واحد
        """
        print("🔄 جاري دمج جميع الميزات...")
        
        # جمع جميع الميزات في قاموس واحد
        all_features = {}
        
        # إضافة ميزات النظام
        if hasattr(self, 'system_features'):
            all_features.update(self.system_features)
        
        # إضافة ميزات الشبكة
        if hasattr(self, 'network_features'):
            all_features.update(self.network_features)
        
        # إضافة ميزات الملفات
        if hasattr(self, 'file_features'):
            all_features.update(self.file_features)
        
        # إضافة ميزات الإنتروبيا
        if hasattr(self, 'entropy_features'):
            all_features.update(self.entropy_features)
        
        # إضافة الميزات الزمنية
        if hasattr(self, 'temporal_features'):
            all_features.update(self.temporal_features)
        
        # إضافة التصنيف
        all_features['label'] = label  # 0: عادي, 1: فدية
        
        # حفظ أسماء الميزات
        self.feature_names = list(all_features.keys())
        
        print(f"✓ تم دمج {len(all_features)} ميزة في المجموع")
        return all_features
    
    def save_features_to_csv(self, features_dict, filename="extracted_features.csv"):
        """
        حفظ الميزات في ملف CSV
        """
        # تحويل القاموس إلى DataFrame
        features_df = pd.DataFrame([features_dict])
        
        # حفظ في Google Drive
        output_file = f"{self.output_path}/features/{filename}"
        features_df.to_csv(output_file, index=False)
        
        print(f"✓ تم حفظ الميزات في: {output_file}")
        return output_file
    
    def generate_sample_data(self, num_samples=100, malicious_ratio=0.3):
        """
        توليد بيانات عينة إذا لم تكن الملفات موجودة
        """
        print("🔧 جاري توليد بيانات عينة...")
        
        # توليد بيانات سجل النظام
        system_data = {
            'timestamp': pd.date_range(start='2024-01-01', periods=num_samples, freq='s'),
            'process_id': np.random.randint(1000, 2000, num_samples),
            'parent_pid': np.random.randint(500, 1500, num_samples),
            'event_type': np.random.choice(['API_CALL', 'PROCESS_CREATE', 'FILE_ACCESS', 'NETWORK_CONNECTION'], num_samples),
            'event_details': ['API call details'] * num_samples
        }
        
        # إضافة بعض الأحداث المشبوهة
        if malicious_ratio > 0:
            malicious_indices = np.random.choice(num_samples, int(num_samples * malicious_ratio), replace=False)
            for idx in malicious_indices:
                system_data['event_details'][idx] = 'cryptographic API call detected'
        
        system_df = pd.DataFrame(system_data)
        
        # توليد بيانات سجل الشبكة
        network_data = {
            'timestamp': pd.date_range(start='2024-01-01', periods=num_samples, freq='s'),
            'src_ip': ['192.168.1.' + str(np.random.randint(1, 100)) for _ in range(num_samples)],
            'dst_ip': np.random.choice(['8.8.8.8', '1.1.1.1', '10.0.0.' + str(np.random.randint(1, 50)), 'external.server.com'], num_samples),
            'dst_port': np.random.choice([80, 443, 22, 3389, 445], num_samples),
            'bytes_sent': np.random.randint(100, 10000, num_samples),
            'protocol': np.random.choice(['TCP', 'UDP'], num_samples)
        }
        
        network_df = pd.DataFrame(network_data)
        
        # توليد بيانات سجل الملفات
        file_data = {
            'timestamp': pd.date_range(start='2024-01-01', periods=num_samples, freq='s'),
            'file_path': ['C:/Users/User/Documents/file' + str(i) + '.txt' for i in range(num_samples)],
            'operation_type': np.random.choice(['READ', 'WRITE', 'DELETE', 'RENAME'], num_samples),
            'file_size': np.random.randint(1000, 100000, num_samples),
            'permission_change': np.random.choice([True, False], num_samples, p=[0.1, 0.9])
        }
        
        file_df = pd.DataFrame(file_data)
        
        # حفظ البيانات المولدة
        system_path = f"{self.output_path}/sample_system_logs.csv"
        network_path = f"{self.output_path}/sample_network_logs.csv"
        file_path = f"{self.output_path}/sample_file_logs.csv"
        
        system_df.to_csv(system_path, index=False)
        network_df.to_csv(network_path, index=False)
        file_df.to_csv(file_path, index=False)
        
        print(f"✓ تم توليد بيانات عينة:")
        print(f"  - سجل النظام: {system_path}")
        print(f"  - سجل الشبكة: {network_path}")
        print(f"  - سجل الملفات: {file_path}")
        
        return system_path, network_path, file_path

# الدالة الرئيسية للتنفيذ
def main():
    """
    الدالة الرئيسية لاستخراج الميزات
    """
    print("=" * 70)
    print("🚀 بدء استخراج الميزات السلوكية لبرامج الفدية")
    print("=" * 70)
    
    # تهيئة مستخرج الميزات
    extractor = BehavioralFeatureExtractor()
    
    # خيار 1: استخدام بيانات حقيقية (إذا كانت الملفات موجودة)
    # خيار 2: توليد بيانات عينة للاختبار
    
    choice = input("هل تريد استخدام بيانات حقيقية (1) أم توليد بيانات عينة (2)؟ ")
    
    if choice == '1':
        # رفع الملفات الحقيقية
        print("\n⬆️ يرجى رفع ملفات CSV الثلاثة:")
        print("1. system_logs.csv (سجل النظام)")
        print("2. network_logs.csv (سجل الشبكة)")
        print("3. file_logs.csv (سجل الملفات)")
        
        # في Google Colab، نستخدم files.upload()
        uploaded = files.upload()
        
        # تحديد أسماء الملفات
        system_file = None
        network_file = None
        file_file = None
        
        for filename in uploaded.keys():
            if 'system' in filename.lower():
                system_file = filename
            elif 'network' in filename.lower():
                network_file = filename
            elif 'file' in filename.lower():
                file_file = filename
        
        if not all([system_file, network_file, file_file]):
            print("⚠️ لم يتم العثور على الملفات الثلاثة المطلوبة، جاري توليد بيانات عينة...")
            system_file, network_file, file_file = extractor.generate_sample_data()
    
    else:
        # توليد بيانات عينة
        system_file, network_file, file_file = extractor.generate_sample_data(
            num_samples=1000, 
            malicious_ratio=0.3
        )
    
    # تحميل الملفات
    system_logs, network_logs, file_logs = extractor.load_csv_files(
        system_file, network_file, file_file
    )
    
    # تنظيف البيانات
    extractor.preprocess_data()
    
    # استخراج الميزات من كل مصدر
    print("\n" + "=" * 70)
    print("🔍 جاري استخراج الميزات...")
    print("=" * 70)
    
    system_features = extractor.extract_system_features()
    network_features = extractor.extract_network_features()
    file_features = extractor.extract_file_features()
    entropy_features = extractor.calculate_entropy_features()
    temporal_features = extractor.extract_temporal_features()
    
    # دمج جميع الميزات
    print("\n" + "=" * 70)
    print("📊 الميزات المستخرجة:")
    print("=" * 70)
    
    all_features = extractor.combine_all_features(label=1)  # افترض أنها فدية للاختبار
    
    # عرض الميزات
    features_df = pd.DataFrame([all_features])
    print("\n📋 ملخص الميزات:")
    print(f"عدد الميزات الإجمالي: {len(all_features)}")
    print("\nأهم 20ات:")
    
    # عرض أهم الميزات (استبعاد التصنيف)
    feature_importance = {}
    for key, value in all_features.items():
        if key != 'label':
            feature_importance[key] = abs(value)
    
    top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:10]
    for feature, importance in top_features:
        print(f"  - {feature}: {importance:.4f}")
    
    # حفظ الميزات
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"behavioral_features_{timestamp}.csv"
    saved_path = extractor.save_features_to_csv(all_features, output_filename)
    
    # حفظ الميزات في ملف JSON للاستخدام لاحقاً
    features_json = {
        'feature_names': extractor.feature_names,
        'features': all_features,
        'extraction_date': timestamp,
        'data_sources': {
            'system_logs': len(system_logs),
            'network_logs': len(network_logs),
            'file_logs': len(file_logs)
        }
    }
    
    json_path = f"{extractor.output_path}/features/features_metadata_{timestamp}.json"
    with open(json_path, 'w') as f:
        json.dump(features_json, f, indent=4, default=str)
    
    print("\n✅ تم استخراج الميزات بنجاح!")
    print(f"📁 الملفات المحفوظة في Google Drive:")
    print(f"  - الميزات: {saved_path}")
    print(f"  - البيانات الوصفية: {json_path}")
    
    # عرض إحصائيات
    print("\n📈 إحصائيات الاستخراج:")
    print(f"  - ميزات النظام: {len(system_features)}")
    print(f"  - ميزات الشبكة: {len(network_features)}")
    print(f"  - ميزات الملفات: {len(file_features)}")
    print(f"  - ميزات الإنتروبيا: {len(entropy_features)}")
    print(f"  - الميزات الزمنية: {len(temporal_features)}")
    print(f"  - الإجمالي: {len(all_features) - 1} ميزة + تصنيف")
    
    return extractor, all_features, saved_path

# تنفيذ البرنامج
if __name__ == "__main__":
    extractor, features, saved_path = main()
    
    print("\n" + "=" * 70)
    print("🎉 اكتملت الخطوة الأولى بنجاح!")
    print("=" * 70)
    print("\nالخطوة التالية: بناء وتدريب نماذج التعلم الآلي")
    print("\nيمكننا الآن المتابعة إلى:")
    print("1. بناء مجموعة بيانات كبيرة من الميزات")
    print("2. تدريب نماذج Random Forest و XGBoost")
    print("3. بناء نموذج LSTM للميزات الزمنية")
    print("4. دمج النماذج في نظام كشف")
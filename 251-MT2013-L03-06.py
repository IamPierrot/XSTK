# ==============================================================================
# B1: THƯ VIỆN (LIBRARIES)
# ==============================================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multicomp import pairwise_tukeyhsd # Dùng cho kiểm định hậu nghiệm ANOVA
import seaborn as sns
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import train_test_split
import os
# Cấu hình hiển thị: Hiện tất cả các cột để dễ nhìn
pd.set_option('display.max_columns', None)
import warnings
warnings.filterwarnings('ignore') # Tắt cảnh báo phiên bản cho gọn output

# ==============================================================================
# B2: ĐỌC FILE (READ DATA)
# ==============================================================================
naStrings = ["\n- ", "", "N/A", "nan"]
data = pd.read_csv("Intel_CPUs.csv", header=0, na_values=naStrings)
print(data.info())
# ==============================================================================
# B3: TIỀN XỬ LÝ DỮ LIỆU (DATA PREPROCESSING)
# ==============================================================================
# Chọn các cột quan trọng cho bài toán định giá CPU
main_data = data[["Product_Collection", "Vertical_Segment", "Recommended_Customer_Price", 
                  "nb_of_Cores", "nb_of_Threads", "Processor_Base_Frequency", "TDP", 
                  "Cache", "Lithography", "Max_Memory_Size", "Max_nb_of_Memory_Channels", 
                  "Max_Memory_Bandwidth", "Instruction_Set"]].copy()
print(main_data.head())
print('Missing values before preprocessing:')
print(main_data.isna().sum()) 
main_data.to_csv("clean_data.csv", index=False, encoding='utf-8')
# 1. Xử lý Product_Collection (Gom nhóm tên sản phẩm)
product_collect = ['Atom', 'Celeron', 'Core', 'Itanium', 'Legacy', 'Pentium', 'Quark', 'Xeon']
for item in product_collect:
    # Tìm tên nhóm trong chuỗi (không phân biệt hoa thường) và gán lại tên chuẩn
    mask = main_data['Product_Collection'].astype(str).str.contains(item, case=False, na=False)
    main_data.loc[mask, 'Product_Collection'] = item

# 2. Xử lý Lithography (Tiến trình sản xuất - nm)
main_data['Lithography'] = main_data['Lithography'].ffill() # Điền dữ liệu thiếu bằng giá trị trước đó
main_data['Lithography'] = pd.to_numeric(main_data['Lithography'].astype(str).str.replace(r" nm$", "", regex=True), errors='coerce')

# 3. Xử lý Recommended_Customer_Price (Biến mục tiêu - Y)
main_data['Recommended_Customer_Price'] = main_data['Recommended_Customer_Price'].astype(str).str.replace(r"\$|,", "", regex=True)

def avg_price(price_range):
    """Hàm xử lý khoảng giá (vd: 100-200 -> 150)"""
    try:
        if '-' in str(price_range):
            parts = str(price_range).split('-')
            return (float(parts[0]) + float(parts[1]))/2
        return float(price_range)
    except:
        return np.nan

main_data['Recommended_Customer_Price'] = main_data['Recommended_Customer_Price'].apply(avg_price)
# Điền giá thiếu dựa trên nhóm sản phẩm (Product_Collection) để tăng độ chính xác
main_data['Recommended_Customer_Price'] = main_data.groupby('Product_Collection')['Recommended_Customer_Price'].transform(lambda x: x.ffill().bfill())

# 4. Xử lý Processor_Base_Frequency (Xung nhịp)
def fre_clean(fre):
    """Chuẩn hóa đơn vị về GHz. Nếu là MHz thì chia 1000"""
    try:
        fre = str(fre)
        if fre.endswith(' GHz'):
            return float(fre.replace(' GHz',''))
        if fre.endswith(' MHz'):
            return float(fre.replace(' MHz','')) / 1000 # Quan trọng: Chia 1000 để đúng tỉ lệ
        return float(fre)
    except:
        return np.nan

main_data['Processor_Base_Frequency'] = main_data['Processor_Base_Frequency'].apply(fre_clean)
# Riêng dòng Mobile thường thiếu xung nhịp, điền bằng giá trị trước đó
mask_mobile = main_data['Vertical_Segment'] == 'Mobile'
main_data.loc[mask_mobile, 'Processor_Base_Frequency'] = main_data.loc[mask_mobile, 'Processor_Base_Frequency'].ffill()

# 5. Xử lý Max_Memory_Size (Dung lượng RAM tối đa)
main_data = main_data[main_data['Max_Memory_Size'].notna()].copy() # Bỏ dòng thiếu RAM

def ch_mem_func(size):
    """Chuẩn hóa đơn vị về GB. Nếu là TB thì nhân 1024"""
    try:
        s = str(size)
        if 'GB' in s:
            return float(s.replace(' GB',''))
        if 'TB' in s:
            return float(s.replace(' TB','')) * 1024
        return float(s)
    except:
        return np.nan
main_data['Max_Memory_Size'] = main_data['Max_Memory_Size'].apply(ch_mem_func)

# 6. Xử lý nb_of_Threads (Số luồng)
# Nếu thiếu luồng, giả định công nghệ Hyper-Threading: Threads = Cores * 2
correlation = main_data['nb_of_Threads'].corr(main_data['nb_of_Cores']) # Kiểm tra tương quan (thường rất cao ~0.99)
main_data['nb_of_Threads'] = main_data['nb_of_Threads'].fillna(main_data['nb_of_Cores'] * 2)

# 7. Xử lý Cache (Bộ nhớ đệm)
# Tách dung lượng (Size) và loại (Type)
cache_split = main_data['Cache'].astype(str).str.split('B', n=1, expand=True)
main_data['Cache_Size'] = cache_split[0]
if cache_split.shape[1] > 1:
    main_data['Cache_Type'] = cache_split[1]
else:
    main_data['Cache_Type'] = np.nan
main_data['Cache_Type'] = main_data['Cache_Type'].str.strip() # Xóa khoảng trắng thừa

# Điền giá trị thiếu cho loại Cache
main_data['Cache_Type'] = main_data['Cache_Type'].replace('', np.nan).fillna('Normal')

def cache_size_clean(size):
    """Chuẩn hóa về đơn vị MB. Nếu là K (KB) thì chia 1024"""
    try:
        s = str(size).strip()
        if 'M' in s:
            return float(s.replace(' M','').replace('M',''))
        # Mặc định còn lại là KB
        return float(s.replace(' K','').replace('K','')) / 1024
    except:
        return np.nan
main_data['Cache_Size'] = main_data['Cache_Size'].apply(cache_size_clean)

# 8. Xử lý TDP (Công suất nhiệt)
main_data['TDP'] = pd.to_numeric(main_data['TDP'].astype(str).str.replace(" W", ""), errors='coerce')
# Điền thiếu theo nhóm Phân khúc (Server/Mobile...) vì mỗi dòng có mức nhiệt đặc trưng
main_data['TDP'] = main_data.groupby('Vertical_Segment')['TDP'].transform(lambda x: x.ffill())

# 9. Xử lý Max_Memory_Bandwidth (Băng thông nhớ)
def bandwidth_clean(mem):
    try:
        return float(str(mem).split()[0])
    except:
        return np.nan
main_data['Max_Memory_Bandwidth'] = main_data['Max_Memory_Bandwidth'].apply(bandwidth_clean)
# Điền thiếu bằng trung vị của nhóm có cùng Số kênh nhớ
main_data['Max_Memory_Bandwidth'] = main_data['Max_Memory_Bandwidth'].fillna(
    main_data.groupby('Max_nb_of_Memory_Channels')['Max_Memory_Bandwidth'].transform('median')
)

# 10. Xử lý Instruction_Set
main_data['Instruction_Set'] = main_data['Instruction_Set'].fillna('64-bit')

print('Missing values after preprocessing:')
print(main_data.isna().sum()) # Kiểm tra lại lần cuối (Nên là 0 hết)
print('Preprocessing Done')
main_data.to_csv("clean_data.csv", index=False, encoding='utf-8')
print("Đã lưu file dữ liệu sạch: clean_data.csv")



# ==============================================================================
# THỐNG KÊ MÔ TẢ (DESCRIPTIVE STATISTICS)
# ==============================================================================
cont_cols = ["Recommended_Customer_Price", "Processor_Base_Frequency", "TDP", 
             "Cache_Size", "Max_Memory_Size", "Max_Memory_Bandwidth"]

# Thống kê biến liên tục (Mean, Min, Max, Quartiles...)
stats_df = main_data[cont_cols].describe().T
stats_df = stats_df[['min', 'std', 'mean', '50%', 'max', '25%', '75%']]
stats_df.columns = ["GTNN", "Do_lech_chuan", "Trung_binh", "Trung_vi", "GTLN", "Q1", "Q3"]
print("\nThống kê biến liên tục:")
print(stats_df)

# Thống kê biến rời rạc
def summary_stats(x):
    x = pd.to_numeric(x, errors='coerce')
    if x.isna().all(): return pd.Series()
    return pd.Series({
        'Trung_binh': x.mean(), 'Do_lech_chuan': x.std(), 
        'GTNN': x.min(), 'GTLN': x.max(), 'Trung_vi': x.median(),
        'Mode': x.mode()[0] if not x.mode().empty else np.nan
    })

stats_discrete = pd.DataFrame({
    'Lithography': summary_stats(main_data['Lithography']),
    'Cores': summary_stats(main_data['nb_of_Cores']),
    'Threads': summary_stats(main_data['nb_of_Threads'])
}).T
print("\nThống kê biến rời rạc:")
print(stats_discrete)

# ==============================================================================
# VẼ BIỂU ĐỒ MÔ TẢ DỮ LIỆU (DESCRIPTIVE PLOTS)
# ==============================================================================
# 1. Scatter Plots (Quan hệ giữa các biến với Giá tiền)
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.flatten()
scatter_vars = ['Processor_Base_Frequency', 'Lithography', 'nb_of_Cores', 'nb_of_Threads', 
                'TDP', 'Cache_Size', 'Max_Memory_Size', 'Max_Memory_Bandwidth']

for i, var in enumerate(scatter_vars):
    axes[i].scatter(main_data[var], main_data['Recommended_Customer_Price'], alpha=0.5)
    axes[i].set_xlabel(var)
    axes[i].set_ylabel('Price ($)')
plt.tight_layout()
plt.show()

# 2. Histograms (Phân phối dữ liệu)
fig, axes = plt.subplots(3, 3, figsize=(15, 15))
axes = axes.flatten()
hist_vars = ['Recommended_Customer_Price'] + scatter_vars # Price + 8 biến kia = 9 biến
for i, var in enumerate(hist_vars):
    axes[i].hist(main_data[var].dropna(), bins=20, edgecolor='black')
    axes[i].set_title(f'Hist of {var}')
plt.tight_layout()
plt.show()

# 3. Boxplots (Phát hiện ngoại lai)
fig, axes = plt.subplots(3, 3, figsize=(15, 15))
axes = axes.flatten()
for i, var in enumerate(hist_vars):
    axes[i].boxplot(main_data[var].dropna())
    axes[i].set_title(f'Boxplot of {var}')
plt.tight_layout()
plt.show()

# ==============================================================================
# THỐNG KÊ SUY DIỄN (INFERENTIAL STATISTICS)
# ==============================================================================
# 1. Kiểm định trung bình 1 mẫu (One Sample t-test) cho TDP
# XỬ LÍ NGOẠI LAI
# Lấy dữ liệu TDP và loại bỏ giá trị rỗng
TDP_val = main_data['TDP'].dropna()
print(f"Số lượng mẫu ban đầu: {len(TDP_val)}")
# --- CÁCH 1: PHÁT HIỆN NGOẠI LAI BẰNG IQR ---
Q1 = TDP_val.quantile(0.25)
Q3 = TDP_val.quantile(0.75)
IQR = Q3 - Q1
lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR
# Lọc dữ liệu: Chỉ giữ lại giá trị nằm trong khoảng an toàn
TDP_val_IQR = TDP_val[(lower_limit <= TDP_val) & (TDP_val <= upper_limit)]

print('Số lượng mẫu sau khi lọc ngoại lai (IQR):', len(TDP_val_IQR))

# --- CÁCH 2: PHÁT HIỆN NGOẠI LAI BẰNG Z-SCORE ---
# Tính Z-score cho từng điểm dữ liệu
# z = (x - mean) / std
z_scores = np.abs(stats.zscore(TDP_val))
# Ngưỡng xác định ngoại lai (thường chọn 3)
threshold = 3
# Lọc dữ liệu: Chỉ giữ lại các điểm có Z-score < 3
TDP_val_zscore = TDP_val[(z_scores < threshold)]
print(f"Số lượng mẫu sau khi lọc ngoại lai (Z-score): {len(TDP_val_zscore)}")


TDP_val= TDP_val_IQR
# Tính khoảng tin cậy 95% (Confidence Interval) bằng hàm chuẩn
confidence_level = 0.95
degrees_freedom = len(TDP_val) - 1
point_estimate_mean = sample_mean = np.mean(TDP_val)
sample_standard_error = stats.sem(TDP_val) # Sai số chuẩn
confidence_interval = stats.t.interval(confidence_level, degrees_freedom, loc=sample_mean, scale=sample_standard_error)
print(f"1. Ước lượng điểm (Trung bình mẫu): {point_estimate_mean:.4f} W")
print(f"2. Ước lượng khoảng tin cậy {confidence_level*100}%: ({confidence_interval[0]:.4f}, {confidence_interval[1]:.4f}) W")
# print(f"=> Ý nghĩa: Với độ tin cậy 95%, trung bình công suất nhiệt của các CPU Intel nằm trong khoảng từ {confidence_interval[0]:.2f}W đến {confidence_interval[1]:.2f}W.")
# Kiểm định T-test: Kiểm tra xem TDP trung bình có bằng 70W không?
# H0: Muy = 70
t_stat, p_val = stats.ttest_1samp(TDP_val, popmean=70)
print('Kiểm định trung bình 1 mẫu cho TDP (mu = 70):')
print(f"t-statistic = {t_stat:.4f}, p-value = {p_val:.5e}")

# 2. Kiểm định trung bình 2 mẫu (Two Sample t-test): Mobile vs Server
print(main_data['Vertical_Segment'].value_counts())
value_counts = main_data['Vertical_Segment'].value_counts()
sample1_name = value_counts.index[0]
sample2_name = value_counts.index[1]
sample1 = main_data[main_data['Vertical_Segment'] == sample1_name]['Processor_Base_Frequency'].dropna()
sample2 = main_data[main_data['Vertical_Segment'] == sample2_name]['Processor_Base_Frequency'].dropna()

# Kiểm tra phương sai đồng nhất bằng Levene Test (Thay vì so sánh thủ công)
stat, p_levene = stats.levene(sample1, sample2)
equal_var = p_levene > 0.05 # Nếu p > 0.05 => Phương sai bằng nhau
print(f"\nPhương sai bằng nhau (Levene p={p_levene:.4f}): {equal_var}")

print(f"Kiểm định trung bình 2 mẫu (Processor_Base_Frequency: {sample1_name} vs {sample2_name}):")
t_stat_2, p_val_2 = stats.ttest_ind(sample1, sample2, equal_var=equal_var)
print(f"t = {t_stat_2:.4f}, p-value = {p_val_2:.5e}")

# 3. MÔ HÌNH ANOVA
print("\n" + "="*50)
print("PHÂN TÍCH ANOVA: Recommended_Customer_Price ~ Vertical_Segment")
print("="*50)

# 1. CHUẨN BỊ DỮ LIỆU: Phân tích sự khác biệt về GIÁ TIỀN giữa các phân khúc
df_anova = main_data[['Vertical_Segment', 'Recommended_Customer_Price']].dropna()
groups = ['Server', 'Desktop', 'Mobile', 'Embedded']

# 2. KIỂM TRA GIẢ ĐỊNH
# A. Vẽ biểu đồ Q-Q Plot (Kiểm tra phân phối chuẩn bằng mắt)
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes = axes.flatten()
for i, g in enumerate(groups):
    data_g = df_anova[df_anova['Vertical_Segment'] == g]['Recommended_Customer_Price']
    stats.probplot(data_g, dist="norm", plot=axes[i])
    axes[i].set_title(f'Q-Q Plot for {g}')
plt.tight_layout()
plt.show()


df_plot = main_data[['Vertical_Segment', 'Recommended_Customer_Price']].dropna()
plt.figure(figsize=(12, 7)) # Tăng chiều ngang một chút cho rộng rãi
sns.boxplot(x='Vertical_Segment', 
            y='Recommended_Customer_Price', 
            data=df_plot, 
            palette="Spectral", # Đổi bảng màu rực rỡ hơn cho 4 nhóm
            showmeans=True,     # Hiện dấu tam giác (Mean)
            meanprops={"marker":"^", "markerfacecolor":"white", "markeredgecolor":"black", "markersize": 8})
plt.title('Phân bố Giá bán theo từng Phân khúc thị trường', fontsize=16, fontweight='bold', color='#333333')
plt.xlabel('Phân khúc (Vertical Segment)', fontsize=13)
plt.ylabel('Giá bán đề xuất ($)', fontsize=13)
plt.grid(axis='y', linestyle='--', alpha=0.5)

# Thêm chú thích số lượng mẫu (n) dưới tên mỗi nhóm (Mẹo nâng cao cho đẹp)
# Tính số lượng từng nhóm
counts = df_plot['Vertical_Segment'].value_counts()
# Lấy danh sách thứ tự các nhóm mà seaborn đã sắp xếp
locs, labels = plt.xticks()
# Cập nhật nhãn trục X có thêm số lượng (n=...)
new_labels = [f'{label.get_text()}\n(n={counts[label.get_text()]})' for label in labels]
plt.xticks(locs, new_labels)
plt.show()
# B. Kiểm định Shapiro-Wilk (Kiểm tra phân phối chuẩn bằng số liệu)
print("\n[1] Kiểm định Shapiro-Wilk:")
for g in groups:
    data_g = df_anova[df_anova['Vertical_Segment'] == g]['Recommended_Customer_Price']
    if len(data_g) >= 3: # Chỉ chạy khi đủ mẫu
        stat, p = stats.shapiro(data_g)
        print(f" - {g:10}: p-value = {p:.5e}")
    else:
        print(f" - {g:10}: Không đủ dữ liệu để kiểm tra")

# C. Kiểm định Levene (Kiểm tra phương sai đồng nhất)
print("\n[2] Kiểm định Levene:")
data_arrays = [df_anova[df_anova['Vertical_Segment']==g]['Recommended_Customer_Price'] for g in groups]
stat, p_lev = stats.levene(*data_arrays)
print(f" - Levene Result: p-value = {p_lev:.5e}")

# 3. CHẠY ANOVA
print("\n[3] Kết quả ANOVA:")
model = smf.ols('Recommended_Customer_Price ~ C(Vertical_Segment)', data=df_anova).fit()
anova_table = sm.stats.anova_lm(model, typ=2)
print(anova_table)

# 4. KẾT LUẬN & HẬU NGHIỆM (Post-hoc)
# p_anova = anova_table['PR(>F)'][0]
# if p_anova < 0.05:
#     print("\n=> KẾT LUẬN: Có sự khác biệt có ý nghĩa thống kê về GIÁ TIỀN giữa các phân khúc.")
    
#     # Chạy Tukey HSD để biết cụ thể nhóm nào khác nhóm nào (Ví dụ: Server đắt hơn Desktop?)
#     print("\n[4] Kiểm định hậu nghiệm Tukey HSD (So sánh từng cặp):")
#     tukey = pairwise_tukeyhsd(endog=df_anova['Recommended_Customer_Price'],
#                               groups=df_anova['Vertical_Segment'],
#                               alpha=0.05)
#     print(tukey)
# else:
#     print("\n=> KẾT LUẬN: Không tìm thấy sự khác biệt về Giá tiền.")
import itertools

print("\n[KET QUA KIEM DINH LSD (FISHER)]")
print(f"{'Cap so sanh':<30} | {'P-value':<12} | {'Ket luan'}")
print("-" * 60)

# Tao tat ca cac cap so sanh
pairs = list(itertools.combinations(groups, 2))

for (g1, g2) in pairs:
    data1 = df_anova[df_anova['Vertical_Segment'] == g1]['Recommended_Customer_Price']
    data2 = df_anova[df_anova['Vertical_Segment'] == g2]['Recommended_Customer_Price']
    
    # Thuc hien T-test doc lap (LSD)
    stat, p = stats.ttest_ind(data1, data2, equal_var=False)
    
    conclusion = "Khac biet" if p < 0.05 else "Giong nhau"
    print(f"{g1} vs {g2:<20} | {p:.2e}     | {conclusion}")

# ==============================================================================
# HỒI QUY TUYẾN TÍNH (LINEAR REGRESSION)
# ==============================================================================
# ==============================================================================
# 5.4. HỒI QUY TUYẾN TÍNH ĐA BIẾN (MULTIPLE LINEAR REGRESSION)
# ==============================================================================
# ==============================================================================
# 5.4. HỒI QUY TUYẾN TÍNH (CẬP NHẬT THEO DỮ LIỆU MỚI)
# ==============================================================================
# ==============================================================================
# 5.4. HỒI QUY TUYẾN TÍNH (CẬP NHẬT THEO DỮ LIỆU MỚI)
# ==============================================================================

# --- HÀM HỖ TRỢ ---

def calculate_vif(X_data):
    """Tính VIF để kiểm tra đa cộng tuyến"""
    vif_data = pd.DataFrame()
    vif_data["Feature"] = X_data.columns
    vif_data["VIF"] = [variance_inflation_factor(X_data.values, i) 
                       for i in range(len(X_data.columns))]
    return vif_data.sort_values(by="VIF", ascending=False)

def backward_elimination_verbose(X, y, threshold_p=0.05):
    """
    Tự động loại bỏ biến có P-value cao > 0.05
    In ra bảng kết quả (Summary) ở MỖI BƯỚC.
    """
    vars = list(X.columns)
    step = 1
    print(f"\n[BẮT ĐẦU] Quá trình loại bỏ biến với {len(vars)} biến ban đầu.")
    
    final_model = None
    
    while len(vars) > 0:
        X_curr = X[vars]
        X_with_const = sm.add_constant(X_curr)
        model = sm.OLS(y, X_with_const).fit()
        
        # --- YÊU CẦU MỚI: HIỂN THỊ BẢNG KẾT QUẢ TỪNG BƯỚC ---
        print(f"\n" + "="*30 + f" KẾT QUẢ MÔ HÌNH BƯỚC {step} " + "="*30)
        print(f"Biến hiện tại: {vars}")
        print(model.summary())
        # ----------------------------------------------------

        # Lấy P-value (bỏ qua const)
        p_values = model.pvalues.drop('const', errors='ignore')
        
        if p_values.empty: 
            final_model = model
            break
            
        max_p = p_values.max()
        feature_max_p = p_values.idxmax()
        
        print(f"\n--- Phân tích Bước {step} ---")
        print(f"Biến có P-value cao nhất: '{feature_max_p}' (P = {max_p:.4f})")
        
        if max_p > threshold_p:
            print(f"--> QUYẾT ĐỊNH: Loại bỏ biến '{feature_max_p}' vì P > {threshold_p}")
            vars.remove(feature_max_p)
            step += 1
        else:
            print(f"--> QUYẾT ĐỊNH: Dừng loại bỏ. Tất cả các biến đều có ý nghĩa thống kê (P <= {threshold_p})")
            final_model = model
            break 
            
    print(f"\n[KẾT THÚC] Danh sách biến cuối cùng ({len(vars)} biến): {vars}")
    return final_model, vars
print("="*60)
print("CHƯƠNG TRÌNH HỒI QUY TUYẾN TÍNH")
print("="*60)

# 1. Đọc dữ liệu
try:
    df = pd.read_csv("clean_data.csv")
    print("1. Đọc dữ liệu thành công!")
except FileNotFoundError:
    print("Lỗi: Không tìm thấy file clean_data.csv")

# 2. Xử lý dữ liệu
df = df.select_dtypes(include=[np.number])
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df = df.dropna()

target_col = 'Recommended_Customer_Price'
if target_col not in df.columns:
    print("Lỗi: Không tìm thấy cột giá!")

# Lọc Outliers

Q1 = df[target_col].quantile(0.25)
Q3 = df[target_col].quantile(0.75)
IQR = Q3 - Q1
lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR
df_clean = df[(df[target_col] >= lower_limit) & (df[target_col] <= upper_limit)].copy()
print(f"2. Đã lọc outliers. Dữ liệu còn lại: {len(df_clean)} dòng.")

# Loại bỏ thủ công các biến gây đa cộng tuyến mạnh
drop_cols = [target_col, 'nb_of_Threads', 'Max_nb_of_Memory_Channels']
if 'Lithography' in df_clean.columns: drop_cols.append('Lithography')

X = df_clean.drop(columns=[c for c in drop_cols if c in df_clean.columns])
y = df_clean[target_col]

# LOG TRANSFORMATION
y_log = np.log1p(y) 

# 3. Chia tập Train/Test
X_train, X_test, y_train_log, y_test_log = train_test_split(X, y_log, test_size=0.2, random_state=42)
print(f"3. Chia dữ liệu: Train ({X_train.shape[0]}), Test ({X_test.shape[0]})")

# 4. Chạy quy trình hồi quy (Đã sửa để hiện bảng từng bước)
final_model, final_vars = backward_elimination_verbose(X_train, y_train_log)

# 5. Kiểm tra VIF cuối cùng
print("\n[Kiểm tra VIF mô hình cuối]")
print(calculate_vif(X_train[final_vars]))

# 6. Đánh giá trên tập Test
X_test_const = sm.add_constant(X_test[final_vars])
y_pred_log = final_model.predict(X_test_const)

# Chuyển ngược về giá thực tế
y_pred_final = np.expm1(y_pred_log)
y_test_final = np.expm1(y_test_log)

# Tính sai số
errors = np.abs(y_test_final - y_pred_final)
mape = np.mean(errors / y_test_final) * 100
rmse = np.sqrt(np.mean((y_test_final - y_pred_final)**2))

# --- YÊU CẦU MỚI: BẢNG SO SÁNH GIÁ THỰC TẾ VS DỰ BÁO ---
print("\n" + "="*30 + " BẢNG SO SÁNH THỰC TẾ VS DỰ BÁO " + "="*30)
comparison_df = pd.DataFrame({
    'Thực tế (USD)': y_test_final,
    'Dự báo (USD)': y_pred_final,
    'Chênh lệch (USD)': y_test_final - y_pred_final,
    '% Sai số': (np.abs(y_test_final - y_pred_final) / y_test_final) * 100
})

# Sắp xếp theo % sai số để dễ nhìn (hoặc sort_index() để ngẫu nhiên)
print(comparison_df.head(15).to_string()) # In 15 dòng đầu tiên
print(f"\n... (Tổng cộng {len(comparison_df)} dòng kiểm tra)")

print("\n" + "="*30 + " KẾT QUẢ ĐÁNH GIÁ TỔNG HỢP " + "="*30)
print(f"MAPE (Sai số % trung bình): {mape:.2f}%")
print(f"RMSE (Sai số trung bình $): {rmse:.2f}")

# Vẽ biểu đồ
plt.figure(figsize=(10, 6))
plt.scatter(y_test_final, y_pred_final, alpha=0.6, color='green', label='Dữ liệu kiểm tra')
min_val = min(y_test_final.min(), y_pred_final.min())
max_val = max(y_test_final.max(), y_pred_final.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Dự đoán hoàn hảo')
plt.xlabel('Giá Thực tế (USD)')
plt.ylabel('Giá Dự báo (USD)')
plt.title('Đánh giá mô hình: Thực tế vs Dự báo')
plt.legend()
plt.grid(True, alpha=0.3)

save_path = os.path.join(os.getcwd(), 'ket_qua_du_doan_final.png')
plt.savefig(save_path)
plt.show()

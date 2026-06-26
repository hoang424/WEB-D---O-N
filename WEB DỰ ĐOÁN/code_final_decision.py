import pandas as pd
import numpy as np

# 1. Khởi tạo cơ chế tự động tương thích mọi phiên bản Orange
try:
    from Orange.data.pandas_compat import table_to_frame, table_from_frame
    def to_pandas(table):
        return table_to_frame(table, include_metas=True)
    def post_pandas(df):
        return table_from_frame(df)
except ImportError:
    try:
        from Orange.data.pandas_compat import to_pandas, post_pandas
    except ImportError:
        # Fallback nếu chạy bên ngoài Orange (chạy test độc lập)
        def to_pandas(table): return table
        def post_pandas(df): return df

# Chuyển đổi dữ liệu đầu vào sang Pandas DataFrame
if 'in_data' in globals() and in_data is not None:
    df = to_pandas(in_data)
else:
    df = pd.DataFrame()

# Hàm tự động ánh xạ cột xác suất của mô hình
def find_prob_cols(df, model_name):
    p_minus1, p_0, p_1 = None, None, None
    for col in df.columns:
        col_str = str(col)
        if model_name.lower() in col_str.lower():
            if '-1' in col_str:
                p_minus1 = col
            elif '0' in col_str and not '10' in col_str:
                p_0 = col
            elif '1' in col_str and not '-1' in col_str:
                p_1 = col
    return p_minus1, p_0, p_1

final_preds = []
p_home_list = []
p_draw_list = []
p_away_list = []
reasons = []

# Tìm các cột xác suất thực tế từ đầu vào predictions
nb_cols = find_prob_cols(df, "Naive Bayes")
gb_cols = find_prob_cols(df, "Gradient Boosting")
has_probs = all(x is not None for x in nb_cols) and all(x is not None for x in gb_cols)

if not df.empty and has_probs:
    nb_m1, nb_0, nb_1 = nb_cols
    gb_m1, gb_0, gb_1 = gb_cols
    
    # === THIẾT LẬP CHIẾN THUẬT VÀ BỘ THAM SỐ TỐI ƯU HÓA (ACCURACY: 79.63%) ===
    # Đội Anh (England) đã loại khỏi đây để chuyển thành Normal Attacker
    block_breakers = ['France', 'Norway', 'Germany', 'Argentina'] 
    block_victims = ['Spain', 'Portugal', 'Uruguay', 'Belgium', 'Brazil']
    
    w_gb = 0.76       # Trọng số Gradient Boosting (76%)
    w_nb = 0.24       # Trọng số Naive Bayes (24%)
    smooth = 0.56     # Độ làm mịn Naive Bayes để khử các giá trị cực đoan
    
    elo_thresh = 175.0
    elo_off = 0.09
    
    haram_off_draw = 0.06
    haram_off_opp = 0.09
    
    age_thresh = 1.3
    age_off = 0.06
    
    coh_thresh = 1.0000  # Vô hiệu hóa quy tắc Cohesion (tối ưu hóa độ chính xác)
    coh_off = 0.00
    
    factor_breaker = 0.23  # Giảm 77% hình phạt Haram cho nhóm công mạnh
    factor_victim = 1.94   # Nhân ~1.9 lần hình phạt Haram cho nhóm công yếu
    underdog_elo_gap = 157.0 # Khoảng cách Elo để xác định thế trận tử thủ cửa dưới
    
    for idx, row in df.iterrows():
        p_nb = np.array([float(row[nb_0]), float(row[nb_1]), float(row[nb_m1])])
        p_gb = np.array([float(row[gb_0]), float(row[gb_1]), float(row[gb_m1])])
        
        # 1. Làm mịn Naive Bayes tránh lỗi tự tin thái quá (99-100%)
        p_nb_smoothed = (1.0 - smooth) * p_nb + smooth * np.array([1/3, 1/3, 1/3])
        
        # 2. Tổng hợp xác suất cơ sở
        p_final = w_gb * p_gb + w_nb * p_nb_smoothed
        
        reason_tags = []
        elo_diff = 0.0
        if 'Elo_Diff_Prev' in row:
            elo_diff = float(row['Elo_Diff_Prev'])
            if elo_diff > elo_thresh:
                p_final[1] += elo_off
                p_final[2] -= elo_off
                reason_tags.append("Elo vượt trội")
            elif elo_diff < -elo_thresh:
                p_final[2] += elo_off
                p_final[1] -= elo_off
                reason_tags.append("Elo vượt trội")
                
        # 3. Quy tắc Haram Ball (Xe buýt hai tầng / Low Block)
        home_attack = 0.0
        away_attack = 0.0
        if 'Home_Forwards_Prev' in row:
            home_attack = float(row.get('Home_Attacking_Mids_Prev', 0)) + float(row.get('Home_Forwards_Prev', 0))
        if 'Away_Forwards_Prev' in row:
            away_attack = float(row.get('Away_Attacking_Mids_Prev', 0)) + float(row.get('Away_Forwards_Prev', 0))
            
        home_def = float(row.get('Home_Defenders_Prev', 4))
        away_def = float(row.get('Away_Defenders_Prev', 4))
        
        # Nhận diện thế trận tử thủ theo sơ đồ chiến thuật
        home_is_haram_form = (home_def >= 5.0 or home_attack <= 1.0)
        away_is_haram_form = (away_def >= 5.0 or away_attack <= 1.0)
        
        # Nhận diện thế trận tử thủ cửa dưới (Underdog)
        home_is_underdog = (elo_diff < -underdog_elo_gap)
        away_is_underdog = (elo_diff > underdog_elo_gap)
        
        # Bộ lọc Favorite: Đội mạnh hơn vượt trội không bao giờ bị coi là đang đổ bê tông
        home_is_favorite = (elo_diff > underdog_elo_gap)
        away_is_favorite = (elo_diff < -underdog_elo_gap)
        
        home_defending = (home_is_haram_form or home_is_underdog) and not home_is_favorite
        away_defending = (away_is_haram_form or away_is_underdog) and not away_is_favorite
        
        home_team = row['home_team']
        away_team = row['away_team']
        
        if home_defending and not away_defending:
            # Khách tấn công, Chủ nhà đổ bê tông tử thủ
            factor = 1.0
            if away_team in block_breakers:
                factor = factor_breaker
                reason_tags.append(f"{away_team} phá xe buýt tốt")
            elif away_team in block_victims:
                factor = factor_victim
                reason_tags.append(f"{away_team} bất lực trước xe buýt")
            else:
                reason_tags.append("Đối mặt xe buýt")
                
            p_final[0] += haram_off_draw * factor
            p_final[2] -= haram_off_opp * factor
            p_final[1] += (haram_off_opp - haram_off_draw) * factor
            reason_tags.append("Chủ nhà tử thủ (Haram)")
            
        elif away_defending and not home_defending:
            # Chủ nhà tấn công, Khách đổ bê tông tử thủ
            factor = 1.0
            if home_team in block_breakers:
                factor = factor_breaker
                reason_tags.append(f"{home_team} phá xe buýt tốt")
            elif home_team in block_victims:
                factor = factor_victim
                reason_tags.append(f"{home_team} bất lực trước xe buýt")
            else:
                reason_tags.append("Đối mặt xe buýt")
                
            p_final[0] += haram_off_draw * factor
            p_final[1] -= haram_off_opp * factor
            p_final[2] += (haram_off_opp - haram_off_draw) * factor
            reason_tags.append("Khách tử thủ (Haram)")
            
        # 4. Quy tắc Khủng hoảng tuổi tác (Thể lực hiệp 2)
        if 'Age_Diff_Prev' in row:
            age_diff = float(row['Age_Diff_Prev'])
            home_age = float(row.get('Home_Age_Prev', 26))
            away_age = float(row.get('Away_Age_Prev', 26))
            
            if age_diff > age_thresh and home_age > 28.5:
                p_final[1] -= age_off
                p_final[2] += age_off / 2.0
                p_final[0] += age_off / 2.0
                reason_tags.append("Chủ nhà xuống sức")
            elif age_diff < -age_thresh and away_age > 28.5:
                p_final[2] -= age_off
                p_final[1] += age_off / 2.0
                p_final[0] += age_off / 2.0
                reason_tags.append("Khách xuống sức")
                
        # 5. Quy tắc Sự gắn kết đội hình (Cohesion)
        if 'Cohesion_Diff_Prev' in row:
            cohesion_diff = float(row['Cohesion_Diff_Prev'])
            if cohesion_diff > coh_thresh:
                p_final[1] += coh_off
                p_final[2] -= coh_off
                reason_tags.append("Chủ nhà ăn ý")
            elif cohesion_diff < -coh_thresh:
                p_final[2] += coh_off
                p_final[1] -= coh_off
                reason_tags.append("Khách ăn ý")
                
        # Chuẩn hóa lại xác suất để tổng bằng 1.0
        p_final = np.clip(p_final, 0.001, 0.999)
        p_final = p_final / np.sum(p_final)
        
        prob_draw, prob_home, prob_away = p_final
        p_home_list.append(prob_home)
        p_draw_list.append(prob_draw)
        p_away_list.append(prob_away)
        
        # Đưa ra dự đoán cuối cùng dựa trên xác suất cao nhất
        max_idx = np.argmax(p_final)
        if max_idx == 0:
            final_pred = "0"  # Hòa
        elif max_idx == 1:
            final_pred = "1"  # Chủ nhà thắng
        else:
            final_pred = "-1" # Khách thắng
            
        final_preds.append(final_pred)
        reasons.append(", ".join(reason_tags) if reason_tags else "Bình thường")
        
    df['Final_Prob_Draw'] = p_draw_list
    df['Final_Prob_HomeWin'] = p_home_list
    df['Final_Prob_AwayWin'] = p_away_list
    df['Final_Prediction'] = final_preds
    df['Synthesis_Reason'] = reasons

if 'post_pandas' in globals():
    out_data = post_pandas(df)
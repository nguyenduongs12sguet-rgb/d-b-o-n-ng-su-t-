import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
#cấu hình của hệ thống 
st.set_page_config(page_title="Potato Forecast (V5.1 - Organic Update)", page_icon="🥔", layout="wide")

# Đường dẫn dữ liệu mặc định 
DEFAULT_DATA_PATH = "C:\\Users\\ht\\Downloads\\Final_Dataset_Advanced_1698rows.csv"
# Tham số mô hình
MODEL_PARAMS = {
    'n_estimators': 150,# Số lượng cây quyết định 
    'max_depth': 12,# mỗi cây được phân bao nhiêu nhánh 
    'min_samples_leaf': 5,# Số mẫu tối thiểu tại mỗi lá
    'random_state': 42,# chọn mẫu ngẫu nhiên để tái lập kết quả
    'n_jobs': -1# số luồng CPU sử dụng 
}
MAX_PENALTY_THRESHOLD = 0.7 # thiết lập mức phạt tối đa là 70% 

#xử lý dữ liệu và huấn luyện mô hình
@st.cache_resource(show_spinner="Đang huấn luyện mô hình từ dữ liệu...") # lưu kết quả huấn luyện để tránh lặp lại
def train_model_from_source(data_source, source_name="Default"):
    try:
        try:
            if hasattr(data_source, 'seek'): data_source.seek(0)
            df = pd.read_csv(data_source, sep=';', decimal=',')
            if len(df.columns) < 5:
                if hasattr(data_source, 'seek'): data_source.seek(0)
                df = pd.read_csv(data_source)
        except Exception as e:
            return None, None, None, f"Lỗi đọc file CSV: {str(e)}"

        required_target = 'Cumulative_Yield_Ton'
        if required_target not in df.columns:
            return None, None, None, f"❌ File thiếu cột Target: '{required_target}'"

        cols_to_drop = ['Cumulative_Yield_Ton', 'Date', 'Yield (Production-Hector M. Ton)', 'Season_ID']
        drop_actual = [c for c in cols_to_drop if c in df.columns]
        
        X = df.drop(columns=drop_actual)
        y = df['Cumulative_Yield_Ton']

        model = RandomForestRegressor(**MODEL_PARAMS)# khởi tạo mô hình với tham số đã định nghĩa
        model.fit(X, y)
        
        avg_stats = {
            'yield_max': y.max(),
            'yield_mean': y.mean(),
            'input_means': X.mean().to_dict(),
            'source': source_name,
            'rows': len(df)
        }
        return model, X.columns, avg_stats, None

    except Exception as e:
        return None, None, None, f"Lỗi hệ thống: {str(e)}"

#giao diện sidebar
st.sidebar.title("Cấu Hình Dữ Liệu")
st.sidebar.markdown("---")

uploaded_file = st.sidebar.file_uploader("📂 Upload Dữ Liệu Mới (.csv)", type=['csv'])

if uploaded_file is not None:
    current_source = uploaded_file
    source_label = f"File Upload: {uploaded_file.name}"
    st.sidebar.success("✅ Đã nhận file mới!")
else:
    current_source = DEFAULT_DATA_PATH
    source_label = "Mặc định (Local Path)"
    st.sidebar.info("ℹ️ Đang dùng dữ liệu gốc")

model, feature_names, avg_stats, error_msg = train_model_from_source(current_source, source_label)

if error_msg:
    st.error(error_msg)
    st.stop()

def apply_expert_rules(raw_pred, inputs):
    current_yield = raw_pred
    logs = []
    
    #về thời gioan và ngày trong mùa
    day = inputs['Day_In_Season']
    if day > 130:
        decay = 0.1 * ((day - 130) / 10)
        current_yield *= (1 - decay)
        logs.append(f"🍂 Quá hạn ({day} ngày): Giảm {decay*100:.1f}%")

    #nhiệt độ cao 
    temp = inputs['avg_temp_C']
    if temp > 30:
        pen = 0.2 if temp <= 35 else 0.8 
        current_yield *= (1 - pen)
        logs.append(f"🔥 Nhiệt cao ({temp}°C): Giảm {pen*100:.0f}%")
    
    # phần trăm may che phủ 
    cloud = inputs.get('cloudcover%', 0)
    cloud_penalty = cloud * 0.0005 
    current_yield *= (1 - cloud_penalty)
    if cloud > 80:
        logs.append(f"☁️ Mây mù dày đặc ({cloud}%): Giảm quang hợp vi mô")

    #stress môi trường
    heat_stress = inputs['Heat_Stress_Days (HSD)']
    temp_shock = inputs['Temp_Shock (TS)']
    frost = inputs.get('Frost_Days (FD)', 0)
    
    stress_pen = 0
    if heat_stress > 5: stress_pen += min(heat_stress * 0.03, 0.3)
    if temp_shock > 2:  stress_pen += 0.1
    if frost > 0:       stress_pen += 0.3 * frost
    
    if stress_pen > 0:
        current_yield *= (1 - stress_pen)
        logs.append(f"⚠️ Stress môi trường: Giảm {stress_pen*100:.1f}%")

    # nước và tưới tiêu
    rain = inputs['precipitation_mm']
    irrigation = inputs['Irrigation_Applied_mm']
    total_water = rain + irrigation
    
    if total_water < 150: 
        current_yield *= 0.5
        logs.append(f"🌵 Thiếu nước nặng ({total_water}mm): Giảm 50%")
    elif total_water < 300:
        current_yield *= 0.85
        logs.append(f"💧 Thiếu nước nhẹ ({total_water}mm): Giảm 15%")
    elif total_water > 800:
        current_yield *= 0.7
        logs.append(f"🌊 Dư nước ({total_water}mm): Giảm 30%")

    #đất và dinh dưỡng 
    
    # 6.1 Cát & Sét
    if inputs['Sand_%'] < 60 or inputs['Clay_%'] > 35:
        current_yield *= 0.8
        logs.append("🧱 Đất bí: Giảm 20%")

    # 6.2 pH
    ph = inputs['pH']
    if ph < 4.8 or ph > 7.5:
        current_yield *= 0.85
        logs.append(f"🧪 pH {ph}: Giảm 15%")

    # phần trăm chất hữu cơ
    om = inputs['Organic_Matter_%']
    
    if 3.0 <= om <= 6.0:
        pass 
    elif om < 3.0:
        gap = 3.0 - om
        pen = gap * 0.05 
        current_yield *= (1 - pen)
        logs.append(f"🍂 Đất nghèo hữu cơ ({om}%): Thấp hơn mức tối ưu 3-6% (Giảm {pen*100:.1f}%)")
    elif om > 6.0:
        pen = 0.05 
        current_yield *= (1 - pen)
        logs.append(f"⚠️ Thừa hữu cơ ({om}%): Nguy cơ ngộ độc/Sâu bệnh (Giảm 5%)")

    # 6.4 NPK
    n, p, k = inputs['Nitrogen_%'], inputs['Phosphorus_mg_kg'], inputs['Potassium_mg_kg']
    if n < 0.15 or p < 15 or k < 80:
        current_yield *= 0.7
        logs.append("📉 Thiếu dinh dưỡng: Giảm 30%")

    # check lại mức phạt tối đa
    loss_ratio = 1 - (current_yield / raw_pred) if raw_pred > 0 else 0
    if loss_ratio > MAX_PENALTY_THRESHOLD and frost == 0:
        current_yield = raw_pred * (1 - MAX_PENALTY_THRESHOLD)
        logs.append("🛡️ Max Penalty Cap")

    return max(0, current_yield), logs

# giao diện chỉnh app 
st.title("🥔 Potato Yield Forecast Pro")
st.caption(f"Đang chạy trên nguồn dữ liệu: **{avg_stats['source']}** ({avg_stats['rows']} mẫu)")

col_input, col_dashboard = st.columns([1, 1.8])

with col_input:
    st.subheader("🛠️ Thiết lập thông số")
    inputs = {}
    
    # nước tưới tiêu
    st.write("---")
    with st.container(border=True):
        st.markdown("##### 💧 Quản lý nước")
        c1, c2 = st.columns(2)
        rain = c1.number_input('Mưa (mm)', 0.0, 3000.0, 100.0, step=10.0)
        irr = c2.number_input('Tưới (mm)', 0.0, 3000.0, 200.0, step=10.0)
        inputs['precipitation_mm'] = rain
        inputs['Irrigation_Applied_mm'] = irr
        
        tw = rain + irr
        if 300 <= tw <= 600: st.caption(f"✅ Tổng: {tw} (Tối ưu)")
        elif tw < 300: st.caption(f"⚠️ Tổng: {tw} (Thiếu)")
        else: st.caption(f"🚫 Tổng: {tw} (Dư)")
    st.write("---")

    #khí hậu và thời gian
    with st.expander("1️⃣ Thời gian & Khí hậu", expanded=True):
        inputs['Day_In_Season'] = st.slider('Ngày (DAS)', 1, 150, 90)
        inputs['Day_of_Year'] = (inputs['Day_In_Season'] + 270) % 365 or 365
        inputs['avg_temp_C'] = st.slider('Nhiệt độ TB (°C)', 5.0, 40.0, 22.0)
        
        cloud = st.slider('Độ phủ mây (%)', 0, 100, 50)
        inputs['cloudcover%'] = cloud
        
        st.markdown("---")
        st.caption("☀️ Bức xạ mặt trời")
        solar_base = st.slider('Bức xạ gốc (W/m2)', 0.0, 400.0, 180.0)
        solar_real = solar_base * (1 - (cloud / 100) * 0.8)
        inputs['solarradiation_W/m2'] = solar_real
        st.caption(f"➡ Thực tế: **{solar_real:.1f} W/m2**")

    # stress môi trường
    with st.expander("2️⃣ Chỉ số Stress"):
        inputs['Heat_Stress_Days (HSD)'] = st.slider('Ngày Sốc nhiệt', 0, 30, 0)
        inputs['Temp_Shock (TS)'] = st.slider('Lần biến động nhiệt', 0, 15, 0)
        inputs['Frost_Days (FD)'] = st.slider('Ngày Sương giá', 0, 10, 0)

    # đất và dinh dưỡng
    with st.expander("3️⃣ Đất & Dinh dưỡng"):
        c1, c2 = st.columns(2)
        inputs['Sand_%'] = c1.slider('Cát (%)', 0, 100, 80)
        inputs['Clay_%'] = c2.slider('Sét (%)', 0, 100, 15)
        inputs['pH'] = st.slider('pH', 4.0, 9.0, 6.0)
        
        # thanh trượt chất hữu cơ với trạng thái 
        st.markdown("**Chất hữu cơ (Organic Matter)**")
        om_val = st.slider('Hữu cơ (%) - Tối ưu 3-6%', 0.0, 10.0, 3.5, step=0.1)
        inputs['Organic_Matter_%'] = om_val
        
        # Hiển thị trạng thái ngay dưới thanh trượt
        if 3.0 <= om_val <= 6.0:
            st.caption("✅ Đất phì nhiêu (Tối ưu)")
        elif om_val < 3.0:
            st.caption("⚠️ Đất nghèo hữu cơ (Cần bổ sung)")
        else:
            st.caption("🚫 Quá thừa hữu cơ (Cẩn thận ngộ độc)")

        st.markdown("---")
        inputs['Nitrogen_%'] = st.number_input('Đạm (N%)', 0.0, 2.0, 0.25)
        inputs['Phosphorus_mg_kg'] = st.number_input('Lân (P)', 0.0, 500.0, 45.0)
        inputs['Potassium_mg_kg'] = st.number_input('Kali (K)', 0.0, 500.0, 200.0)
        inputs['Moisture_Content_%'] = st.slider('Độ ẩm đất (%)', 0, 100, 70)

    # vật lý đất
    with st.expander("4️⃣ Vật lý đất"):
        inputs['Bulk_Density_g_cm3'] = st.slider('Dung trọng', 0.5, 2.0, 1.1)
        inputs['Soil_Compaction_kPa'] = st.slider('Độ nén', 0, 500, 100)
        inputs['Tuber_Yield_Potential_kg_ha'] = 80000.0

    # chuẩn bị DataFrame đầu vào cho mô hình
    defaults = avg_stats['input_means']
    for col in feature_names:
        if col not in inputs:
            inputs[col] = defaults.get(col, 0)
    input_df = pd.DataFrame([inputs])[feature_names]

#dashboard kết quả
with col_dashboard:
    ai_raw_pred = model.predict(input_df)[0]
    final_pred, rule_logs = apply_expert_rules(ai_raw_pred, inputs)
    
    st.header("📊 Kết Quả Phân Tích")
    
    m1, m2, m3 = st.columns(3)
    with m1: st.metric("AI Model (Raw)", f"{ai_raw_pred:,.4f}", "Tấn/ha")
    with m2: 
        diff = final_pred - ai_raw_pred
        st.metric("Dự báo cuối cùng", f"{final_pred:,.4f}", f"{diff:,.4f}", delta_color="normal")
    with m3:
        pct = (final_pred / avg_stats['yield_max']) * 100
        st.metric("Hiệu suất", f"{pct:.2f}%", "so với Max")

    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = final_pred,
        number = {'valueformat': ",.2f"},
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Năng Suất (Tấn/ha)"},
        gauge = {
            'axis': {'range': [None, avg_stats['yield_max'] * 1.1]},
            'bar': {'color': "#27AE60" if not rule_logs else "#E67E22"},
            'steps': [
                {'range': [0, avg_stats['yield_mean']], 'color': "#F2F3F4"},
                {'range': [avg_stats['yield_mean'], avg_stats['yield_max']], 'color': "#D5F5E3"}],
            'threshold': {'line': {'color': "red", 'width': 4}, 'thickness': 0.75, 'value': avg_stats['yield_max']}
        }
    ))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📝 Nhật ký hệ thống")
    if rule_logs:
        with st.container(border=True):
            st.error("Yếu tố hạn chế:")
            for log in rule_logs:
                st.write(f"🔻 {log}")
    else:
        st.success("✅ Điều kiện sinh trưởng TỐT.")

    with st.expander("🔍 Dữ liệu chi tiết"):
        st.dataframe(input_df)
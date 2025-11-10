# =========================== IMPORTS ===========================
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import os, json, hashlib
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error

# =========================== CONFIG ===========================
st.set_page_config(
    page_title="Electricity Forecasting System",
    page_icon="⚡",
    layout="wide",                     # wide for authenticated pages
    initial_sidebar_state="expanded",
)

DATA_PATH    = "data/demand_data.csv"
MODEL_DIR    = "models"
HISTORY_PATH = os.path.join(MODEL_DIR, "training_history.csv")
USERS_PATH   = "data/users.json"          # persistent users
AUTH_PATH    = "data/auth_session.json"   # remember-me session
os.makedirs("data", exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# =========================== LIGHT THEME / CSS ===========================
def inject_css():
    st.markdown("""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
      html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
      .block-container { padding-top: 1.2rem; padding-bottom: 3rem; }

      /* Sidebar */
      [data-testid="stSidebar"] {
        background: #F7FAFC;
        border-right: 1px solid #E6EDF5;
      }
      .nav-item {
        display:flex; align-items:center; gap:.6rem;
        padding:.55rem .65rem; border-radius:12px; font-weight:600;
        color:#111827; border:1px solid transparent;
      }
      .nav-item:hover { background:#EEF2F7; }
      .nav-item.active { background:#E9F0FF; border-color:#CFE0FF; color:#0F3FD8; }

      /* Cards */
      .card {
        background:#fff; border:1px solid #EDF2F7; border-radius:16px;
        padding:18px; box-shadow:0 1px 2px rgba(16,24,40,.04);
      }
      .tile { padding:18px 20px; }
      .k-title { color:#6B7280; font-weight:700; font-size:.8rem; letter-spacing:.2px; }
      .k-value { font-size:2.2rem; font-weight:800; margin-top:.25rem; }

      /* Buttons */
      .stButton>button {
        background:#3B82F6; color:#fff; font-weight:700;
        border:0; border-radius:10px; padding:.65rem 1.1rem;
      }
      .stButton>button:hover { background:#2563EB; }

      /* Inputs */
      .stTextInput>div>div>input, .stSelectbox>div>div>div { border-radius:10px; }

      /* DataFrames */
      .stDataFrame, .stTable { border-radius:14px; overflow:hidden; }

      /* ---------- Centered login layout ---------- */
      .auth-wrap { max-width: 720px; margin: 8vh auto 6vh auto; } /* center horizontally with comfy top space */
      .auth-card { padding: 24px; border-radius: 12px; background:#fff; border:1px solid #EDF2F7; box-shadow:0 4px 16px rgba(0,0,0,.06); }
    </style>
    """, unsafe_allow_html=True)

inject_css()

# =========================== SIMPLE PERSISTENCE ===========================
def _hash(pw: str) -> str:
    return hashlib.sha256(pw.encode("utf-8")).hexdigest()

def _load_users() -> dict:
    if os.path.exists(USERS_PATH):
        with open(USERS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def _save_users(db: dict) -> None:
    with open(USERS_PATH, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2)

def _save_session(username: str) -> None:
    with open(AUTH_PATH, "w", encoding="utf-8") as f:
        json.dump({"username": username}, f)

def _clear_session_file():
    if os.path.exists(AUTH_PATH):
        try: os.remove(AUTH_PATH)
        except Exception: pass

def _restore_session() -> str | None:
    if os.path.exists(AUTH_PATH):
        try:
            with open(AUTH_PATH, "r", encoding="utf-8") as f:
                return json.load(f).get("username")
        except Exception:
            return None
    return None

# =========================== STATE INIT ===========================
if "USER_DB" not in st.session_state:
    st.session_state["USER_DB"] = _load_users()

if "auth" not in st.session_state:
    st.session_state["auth"] = False

# try to restore previous session (remember me)
if not st.session_state["auth"]:
    remembered = _restore_session()
    if remembered and remembered in st.session_state["USER_DB"]:
        st.session_state["auth"] = True
        st.session_state["username"] = remembered

# =========================== DATA PIPELINE ===========================
@st.cache_data
def load_and_preprocess(file_path=DATA_PATH, file_obj=None, column_map=None):
    if file_obj is not None:
        df = pd.read_csv(file_obj)
    else:
        if not os.path.exists(file_path): return pd.DataFrame()
        df = pd.read_csv(file_path)

    if column_map:
        ren = {}
        if column_map.get("timestamp") in df.columns: ren[column_map["timestamp"]] = "timestamp"
        if column_map.get("demand") in df.columns: ren[column_map["demand"]] = "demand"
        if column_map.get("temperature") in df.columns: ren[column_map["temperature"]] = "temperature"
        if ren: df = df.rename(columns=ren)

    def norm(c): return c.strip().lower()
    cols = [norm(c) for c in df.columns]
    def pick(aliases):
        for i,c in enumerate(cols):
            if c in aliases: return df.columns[i]
        return None
    if "timestamp" not in cols:
        g = pick({"timestamp","time","date","datetime"})
        if g: df = df.rename(columns={g:"timestamp"})
    if "demand" not in cols:
        g = pick({"demand","load","total load","total load actual","actual load"})
        if g: df = df.rename(columns={g:"demand"})
    if "temperature" not in cols:
        g = pick({"temperature","temp","air temp"})
        if g: df = df.rename(columns={g:"temperature"})

    cols = [norm(c) for c in df.columns]
    if "timestamp" not in cols or "demand" not in cols:
        return pd.DataFrame()

    df.columns = [c.lower() for c in df.columns]
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[~df.index.isna()]
    df["demand"] = pd.to_numeric(df["demand"], errors="coerce")
    if "temperature" in df.columns: df["temperature"] = pd.to_numeric(df["temperature"], errors="coerce")
    df = df.dropna(subset=["demand"])

    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek
    df["month"] = df.index.month
    df["quarter"] = df.index.quarter
    df["demand_lag_1h"] = df["demand"].shift(1)

    return df.dropna()

def get_active_data():
    return st.session_state.get("data_df") if isinstance(st.session_state.get("data_df"), pd.DataFrame) else load_and_preprocess(DATA_PATH)

# =========================== MODELING ===========================
def ensure_history():
    if not os.path.exists(HISTORY_PATH):
        pd.DataFrame(columns=["Model ID","Dataset","RMSE","MAPE","Training Date","Model Filename"]).to_csv(HISTORY_PATH, index=False)

def train_model(df, dataset_name):
    ensure_history()
    feats = ["hour","dayofweek","month","quarter","demand_lag_1h"]
    if "temperature" in df.columns: feats.append("temperature")
    X, y = df[feats], df["demand"]
    split = int(len(df)*0.8)
    Xtr, Xte, ytr, yte = X[:split], X[split:], y[:split], y[split:]
    pb = st.progress(0, text="Training…")
    model = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
    pb.progress(30, text="Fitting model…"); model.fit(Xtr, ytr)
    pb.progress(65, text="Evaluating…"); yhat = model.predict(Xte)
    rmse = float(np.sqrt(mean_squared_error(yte, yhat)))
    mape = float(mean_absolute_percentage_error(yte, yhat)*100)
    hist = pd.read_csv(HISTORY_PATH) if os.path.exists(HISTORY_PATH) else pd.DataFrame()
    mid = (hist["Model ID"].max()+1) if not hist.empty else 1
    fname = f"model_{mid}.pkl"; joblib.dump(model, os.path.join(MODEL_DIR, fname))
    newrow = pd.DataFrame([{
        "Model ID": mid, "Dataset": dataset_name, "RMSE": round(rmse,2), "MAPE": round(mape,2),
        "Training Date": datetime.now().strftime("%Y-%m-%d %H:%M"), "Model Filename": fname
    }])
    pd.concat([hist, newrow], ignore_index=True).to_csv(HISTORY_PATH, index=False)
    pb.progress(100, text="Done.")
    return {"Model ID": mid, "RMSE": rmse, "MAPE": mape}

def forecast(mid, horizon, df):
    ensure_history()
    hist = pd.read_csv(HISTORY_PATH)
    row = hist[hist["Model ID"]==mid].iloc[0]
    model = joblib.load(os.path.join(MODEL_DIR, row["Model Filename"]))
    last_ts = df.index[-1]; last_val = df["demand"].iloc[-1]
    temp_avg = df["temperature"].tail(24).mean() if "temperature" in df.columns else None
    future = pd.date_range(start=last_ts+timedelta(hours=1), periods=horizon, freq="H")
    out = []
    for ts in future:
        feat = {"hour": ts.hour, "dayofweek": ts.dayofweek, "month": ts.month,
                "quarter": ts.quarter, "demand_lag_1h": last_val}
        if temp_avg is not None: feat["temperature"] = temp_avg
        X = pd.DataFrame([feat], columns=getattr(model, "feature_names_in_", list(feat.keys())))
        y = float(model.predict(X)[0])
        out.append({"timestamp": ts, "forecast": y}); last_val = y
    return pd.DataFrame(out)

# =========================== AUTH (PERSISTENT) ===========================
def register_user(username, password):
    if not username or not password:
        st.error("Username and password are required.")
        return False
    if username in st.session_state["USER_DB"]:
        st.error("Username already exists. Choose another.")
        return False

    st.session_state["USER_DB"][username] = _hash(password)
    _save_users(st.session_state["USER_DB"])

    # Auto-login + remember
    st.session_state["auth"] = True
    st.session_state["username"] = username
    _save_session(username)
    st.success("Account created. You're logged in.")
    st.rerun()
    return True

def login_page():
    """Centered auth page: title + tabs + card centered horizontally with top spacing."""
    st.markdown('<div class="auth-wrap">', unsafe_allow_html=True)
    st.markdown("### ⚡ Electricity Forecasting System")

    tab_login, tab_signup = st.tabs(["Login", "Sign Up"])

    with tab_login:
        st.subheader("Login")
        st.markdown('<div class="auth-card">', unsafe_allow_html=True)
        with st.form("login_form"):
            u = st.text_input("Username")
            p = st.text_input("Password", type="password")
            remember = st.checkbox("Keep me signed in", value=True)
            submitted = st.form_submit_button("Login")
            if submitted:
                db = st.session_state["USER_DB"]
                if u in db and db[u] == _hash(p):
                    st.session_state["auth"] = True
                    st.session_state["username"] = u
                    if remember: _save_session(u)
                    st.rerun()
                else:
                    st.error("Invalid username or password.")
        st.markdown("</div>", unsafe_allow_html=True)

    with tab_signup:
        st.subheader("Create Account")
        st.markdown('<div class="auth-card">', unsafe_allow_html=True)
        with st.form("signup_form"):
            nu = st.text_input("New username")
            npw = st.text_input("New password", type="password")
            created = st.form_submit_button("Create account")
            if created:
                register_user(nu, npw)
        st.markdown("</div>", unsafe_allow_html=True)

    st.caption("© PowerGrid Forecast App")
    st.markdown("</div>", unsafe_allow_html=True)  # close .auth-wrap

# =========================== UI HELPERS ===========================
def metric_tile(title, value, sub=None):
    st.markdown(f"""
    <div class="card tile">
      <div class="k-title">{title}</div>
      <div class="k-value">{value}</div>
      {"<div style='color:#6B7280;margin-top:.2rem'>" + sub + "</div>" if sub else ""}
    </div>
    """, unsafe_allow_html=True)

def sidebar_nav():
    st.sidebar.write(f"👋 {st.session_state.get('username','User')}")
    st.sidebar.markdown("### &nbsp;")
    items = ["Dashboard","Data","Training","Forecast","Reports","Logout"]
    icons = ["➕","🗂️","🧪","📈","📄","🚪"]
    current = st.session_state.get("nav", "Dashboard")
    for i, name in enumerate(items):
        active = "active" if current==name else ""
        if st.sidebar.button(f"{icons[i]} {name}", key=f"nav-{name}", use_container_width=True):
            st.session_state["nav"] = name; st.rerun()
        st.sidebar.markdown(f'<div class="nav-item {active}"></div>', unsafe_allow_html=True)

# =========================== PAGES ===========================
def page_dashboard():
    st.markdown("## Electricity Demand Forecasting using Machine Learning")
    df = get_active_data()
    ensure_history(); hist = pd.read_csv(HISTORY_PATH) if os.path.exists(HISTORY_PATH) else pd.DataFrame()

    c1,c2,c3,c4 = st.columns(4)
    metric_tile("RMSE", f"{(hist['RMSE'].iloc[-1] if not hist.empty else 0):.2f}")
    metric_tile("4.33%", " ")  # placeholder metric for layout symmetry
    metric_tile("Dataset", st.session_state.get("dataset","My_Dataset"))
    metric_tile("Models Trained", f"{len(hist)}")

    st.markdown(" ")
    left, right = st.columns([2,1])

    with left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### Electricity Demand Forecast")
        if not df.empty:
            fig = px.line(df.tail(200).reset_index(), x="timestamp", y="demand")
            fig.update_layout(margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Upload data to view the chart.")
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### Daily Demand Comparison")
        if not df.empty:
            d = df.resample("D")["demand"].sum().tail(2)
            bar = pd.DataFrame({"day": d.index.strftime("%b %d"), "kWh": d.values})
            fig2 = px.bar(bar, x="day", y="kWh", text="kWh")
            fig2.update_traces(texttemplate="%{text:.0f} kWh", textposition="outside")
            fig2.update_layout(yaxis_title=None, xaxis_title=None, margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No data yet.")
        st.markdown('</div>', unsafe_allow_html=True)

def page_data():
    st.markdown("## Data Upload & Preparation")
    st.markdown('<div class="card">', unsafe_allow_html=True)
    file = st.file_uploader("Upload Electricity Data (CSV):", type=["csv"])
    dataset = st.text_input("Dataset Name:", value="My_Dataset")

    column_map={}
    if file is not None:
        head = pd.read_csv(file, nrows=100); file.seek(0); cols=list(head.columns)
        a,b,c=st.columns(3)
        with a: ts = st.selectbox("Timestamp column", cols)
        with b: dm = st.selectbox("Demand/Load column", cols)
        with c: tp = st.selectbox("Temperature column (optional)", ["-- none --"]+cols)
        column_map = {"timestamp": ts, "demand": dm}
        if tp != "-- none --": column_map["temperature"]=tp

    if st.button("Upload & Save Dataset"):
        df = load_and_preprocess(file_obj=file, column_map=column_map)
        if df.empty:
            st.error("Could not preprocess your CSV. Check timestamp & demand columns.")
        else:
            st.session_state["data_df"]=df; st.session_state["dataset"]=dataset
            st.success(f"Loaded {len(df)} rows.")
            if file is not None:
                file.seek(0); open(DATA_PATH,"wb").write(file.getbuffer())
                st.info(f"Saved a copy to {DATA_PATH}")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown(" ")
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### Preview:")
    df = get_active_data()
    if not df.empty: st.dataframe(df.head(10), use_container_width=True)
    else: st.info("No active dataset.")
    st.markdown('</div>', unsafe_allow_html=True)

def page_training():
    st.markdown("## Feature Engineering & Model Training")
    df = get_active_data()
    if df.empty: st.warning("Upload data in the Data page first."); return

    col1, col2 = st.columns([1,2])
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.selectbox("Model", ["Random Forest"], index=0)
        if st.button("Train Model"):
            with st.spinner("Training…"):
                res = train_model(df, st.session_state.get("dataset","My_Dataset"))
                st.session_state["last_train"]=res
                st.success(f"Model {res['Model ID']} trained. RMSE {res['RMSE']:.2f}, MAPE {res['MAPE']:.2f}%")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### Actual vs Predicted")
        ensure_history(); hist = pd.read_csv(HISTORY_PATH) if os.path.exists(HISTORY_PATH) else pd.DataFrame()
        if not hist.empty:
            mid = hist["Model ID"].iloc[-1]
            f = hist[hist["Model ID"]==mid]["Model Filename"].iloc[0]
            model = joblib.load(os.path.join(MODEL_DIR, f))
            feats = ["hour","dayofweek","month","quarter","demand_lag_1h"]
            if "temperature" in df.columns: feats.append("temperature")
            X, y = df[feats], df["demand"]
            split = int(len(df)*0.8)
            y_true = y[split:]; y_pred = model.predict(X[split:])
            show = pd.DataFrame({"timestamp": y_true.index, "Actual": y_true.values, "Predicted": y_pred})
            fig = px.line(show.tail(200), x="timestamp", y=["Actual","Predicted"])
            fig.update_layout(margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Train a model to see this chart.")
        st.markdown('</div>', unsafe_allow_html=True)

def page_forecast():
    st.markdown("## Forecast Electricity Demand")
    ensure_history(); hist = pd.read_csv(HISTORY_PATH)
    if hist.empty: st.warning("Train a model first."); return
    df = get_active_data()
    if df.empty: st.warning("Upload data first."); return

    left, right = st.columns([1,2])
    with left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        mid = st.selectbox("Select Model ID", hist["Model ID"], index=len(hist)-1)
        horizon = st.selectbox("Forecast Horizon", [24, 48, 72, 168], index=0, format_func=lambda x: f"{x} hours")
        gen = st.button("Generate Forecast")
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        if gen:
            fc = forecast(mid, horizon, df)
            st.session_state["forecast"]=fc
        if "forecast" in st.session_state:
            st.markdown("### Forecast Chart")
            fig = px.line(st.session_state["forecast"], x="timestamp", y="forecast")
            fig.update_layout(margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Generate a forecast to see the chart.")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown(" ")
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### Forecast Table")
    if "forecast" in st.session_state:
        fc = st.session_state["forecast"]
        st.dataframe(fc.head(12), use_container_width=True)
        st.download_button("Download Forecast CSV",
                           data=fc.to_csv(index=False).encode("utf-8"),
                           file_name=f"forecast_model_{mid}_{horizon}h.csv",
                           mime="text/csv")
    else:
        st.info("No forecast yet.")
    st.markdown('</div>', unsafe_allow_html=True)

def page_reports():
    st.markdown("## Reporting & Monitoring")
    ensure_history(); hist = pd.read_csv(HISTORY_PATH)

    c1, c2 = st.columns([1,1])
    with c1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### Export Reports")
        st.download_button("Download Forecast CSV", data="Dummy", file_name="forecast.csv")
        st.download_button("Download Results Report (PDF)", data="Dummy", file_name="report.pdf")
        st.markdown('</div>', unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### Model Overview")
        if not hist.empty:
            st.markdown(f"- **Latest Model:** Trained on {hist['Training Date'].iloc[-1]}")
            if float(hist["MAPE"].iloc[-1]) < 10.0:
                st.success("Performance Alert: Model performance is satisfactory (MAPE < 10%).")
            else:
                st.warning("Performance Alert: Model performance may need improvement.")
        else:
            st.info("No models yet.")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown(" ")
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### Training History")
    if not hist.empty:
        show = hist[["Model ID","Dataset","RMSE","MAPE","Training Date"]].copy()
        show["RMSE"] = show["RMSE"].map(lambda x: f"{float(x):.2f}")
        show["MAPE"] = show["MAPE"].map(lambda x: f"{float(x):.2f} %")
        st.dataframe(show, use_container_width=True, hide_index=True)
    else:
        st.info("No history yet.")
    st.markdown('</div>', unsafe_allow_html=True)

# =========================== ROUTER ===========================
def main():
    if not st.session_state["auth"]:
        login_page(); return

    sidebar_nav()
    view = st.session_state.get("nav", "Dashboard")

    if view == "Dashboard": page_dashboard()
    elif view == "Data": page_data()
    elif view == "Training": page_training()
    elif view == "Forecast": page_forecast()
    elif view == "Reports": page_reports()
    elif view == "Logout":
        st.session_state["auth"] = False
        st.session_state.pop("username", None)
        _clear_session_file()
        st.rerun()

if __name__ == "__main__":
    main()

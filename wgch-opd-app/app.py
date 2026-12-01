"""WGCH OPD dashboard - reads the client's live system (API), falls back to CSV files."""
import os, time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

load_dotenv()
BASE = os.getenv("WGCH_BASE_URL", "https://strike-countries-memorabilia-barn.trycloudflare.com/api/client/e01b8d110f12d49e")
KEY = os.getenv("WGCH_API_KEY", "")
DAY_HOURS = 8  # assumed clinic day 09:00-17:00 (from slot times)

st.set_page_config(page_title="WGCH OPD Assistant", page_icon="🏥", layout="wide")


# ------------------------------------------------------------------ data
def fetch_all(resource, page=200, max_retries=6):
    """Read every page from the client's system; wait and retry when it answers 503."""
    rows, offset = [], 0
    while True:
        for _ in range(max_retries):
            r = requests.get(f"{BASE}/{resource}", headers={"x-api-key": KEY},
                             params={"limit": page, "offset": offset}, timeout=30)
            if r.status_code == 503:
                time.sleep(int(r.headers.get("Retry-After", 2)))
                continue
            r.raise_for_status()
            break
        else:
            raise RuntimeError(f"{resource}: gave up at offset {offset}")
        data = r.json()
        batch = data if isinstance(data, list) else next(v for v in data.values() if isinstance(v, list))
        rows += batch
        if len(batch) < page:
            break
        offset += page
    return pd.DataFrame(rows)


@st.cache_data(show_spinner="Reading the client's system...", ttl=600)
def load_data(force_csv=False):
    source = "live API"
    try:
        if force_csv or not KEY:
            raise RuntimeError("API skipped")
        appt, docs = fetch_all("appointments"), fetch_all("doctors")
    except Exception:
        source = "CSV files"
        here = Path(__file__).parent
        appt = pd.read_csv(next(p for p in [here / "appointments.csv", here / "data" / "appointments.csv"] if p.exists()))
        docs = pd.read_csv(next(p for p in [here / "doctors.csv", here / "data" / "doctors.csv"] if p.exists()))
    n_before = len(appt)
    appt = appt.drop_duplicates().reset_index(drop=True)
    appt["slot_date"] = pd.to_datetime(appt.slot_date)
    appt["dow"] = appt.slot_date.dt.day_name()
    appt["hour"] = appt.slot_time.str[:2].astype(int)
    appt["no_show"] = (appt.status == "no_show").astype(int)
    appt["lead_bucket"] = pd.cut(appt.booking_lead_days, [-1, 7, 14, 1000], labels=["0-7d", "8-14d", ">14d"]).astype(str)
    appt = appt.merge(docs[["doctor_id", "consult_minutes"]], on="doctor_id", how="left")
    return appt, docs, source, n_before - len(appt)


FEATS_CAT = ["doctor_id", "department", "visit_type", "booking_channel", "patient_age_band", "dow"]
FEATS_NUM = ["booking_lead_days", "hour"]


@st.cache_resource(show_spinner="Training no-show model...")
def train_model(appt: pd.DataFrame):
    m = appt[appt.status != "cancelled"]
    train = m.slot_date < "2026-08-01"
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), FEATS_CAT)],
                            remainder="passthrough")
    pipe = Pipeline([("pre", pre),
                     ("gb", GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42))])
    X = m[FEATS_CAT + FEATS_NUM]
    pipe.fit(X[train], m.no_show[train])
    auc = roc_auc_score(m.no_show[~train], pipe.predict_proba(X[~train])[:, 1])
    return pipe, auc


# ------------------------------------------------------------------ page
st.title("🏥 Western Ghats Clinic & Hospital - OPD Assistant")
st.caption("Finds idle consulting time and the bookings most likely to be no-shows, so staff can confirm or backfill them.")

with st.sidebar:
    st.header("Data")
    force_csv = st.checkbox("Use CSV files instead of live API", value=False)
    if st.button("Reload data"):
        load_data.clear()
    appt, docs, source, n_dups = load_data(force_csv)
    st.success(f"Loaded from: {source}")
    st.caption(f"{len(appt):,} appointments · {n_dups} duplicate rows removed")
    if source == "CSV files" and not force_csv:
        st.warning("Live API not reachable (or no key in .env) - showing CSV data.")

    st.header("Filters")
    depts = sorted(appt.department.unique())
    sel_depts = st.multiselect("Department", depts, default=depts)
    dmin, dmax = appt.slot_date.min().date(), appt.slot_date.max().date()
    sel_dates = st.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)

if len(sel_dates) != 2:
    st.info("Pick a start and end date.")
    st.stop()
f = appt[appt.department.isin(sel_depts) & appt.slot_date.between(pd.Timestamp(sel_dates[0]), pd.Timestamp(sel_dates[1]))]
done = f[f.status == "completed"]

# utilisation per doctor
per_day = done.groupby(["doctor_id", "slot_date"]).agg(n=("appointment_id", "count"), mins=("consult_minutes", "sum")).reset_index()
util = per_day.groupby("doctor_id").agg(patients_per_day=("n", "mean"), consult_hours=("mins", lambda m: m.mean() / 60)).reset_index()
util["utilisation_pct"] = util.consult_hours / DAY_HOURS * 100
util = util.merge(docs[["doctor_id", "department", "consult_minutes"]], on="doctor_id")
wait = done.groupby("doctor_id").wait_minutes.mean().rename("avg_wait_min").reset_index()
util = util.merge(wait, on="doctor_id")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Appointments", f"{len(f):,}")
c2.metric("No-show rate", f"{f.no_show.mean():.1%}")
c3.metric("Avg wait (completed)", f"{done.wait_minutes.mean():.1f} min")
c4.metric("Avg doctor utilisation", f"{util.utilisation_pct.mean():.0f}%", help="Consulting time as % of an assumed 8h day")

tab1, tab2, tab3, tab4 = st.tabs(["Idle time & waits", "No-show patterns", "Risk check (AI)", "Impact"])

# ---- tab 1
with tab1:
    a, b = st.columns(2)
    fig = px.bar(util.sort_values("doctor_id"), x="doctor_id", y="utilisation_pct", color="department",
                 labels={"utilisation_pct": "% of 8h day consulting", "doctor_id": "Doctor"},
                 title="Doctors are idle most of the day")
    a.plotly_chart(fig, width="stretch")
    util["flag"] = np.where(util.avg_wait_min > 30, "Outlier", "Normal")
    fig = px.bar(util.sort_values("doctor_id"), x="doctor_id", y="avg_wait_min", color="flag",
                 color_discrete_map={"Outlier": "#c0392b", "Normal": "#1b6b73"},
                 labels={"avg_wait_min": "Average wait (min)", "doctor_id": "Doctor"}, title="Average wait by doctor")
    b.plotly_chart(fig, width="stretch")
    out = util[util.avg_wait_min > 30]
    if len(out):
        d = out.iloc[0].doctor_id
        hw = done[done.doctor_id == d].groupby("hour").wait_minutes.mean().reset_index()
        st.error(f"**{d} ({out.iloc[0].department})** waits {out.iloc[0].avg_wait_min:.0f} min on average vs "
                 f"{util[util.avg_wait_min <= 30].avg_wait_min.mean():.0f} for the others - and the delay is the same at every hour, "
                 "so it is an operations issue (start time / consult length), not something AI should predict.")
        st.plotly_chart(px.line(hw, x="hour", y="wait_minutes", markers=True, title=f"{d}: wait by hour (flat = constant offset)",
                                labels={"wait_minutes": "Average wait (min)"}), width="stretch")
    st.dataframe(util.drop(columns="flag").round(1), width="stretch", hide_index=True)

# ---- tab 2
with tab2:
    a, b = st.columns(2)
    piv = f[f.status != "cancelled"].groupby(["booking_channel", "lead_bucket"]).no_show.mean().reset_index()
    fig = px.bar(piv, x="lead_bucket", y="no_show", color="booking_channel", barmode="group",
                 category_orders={"lead_bucket": ["0-7d", "8-14d", ">14d"]},
                 labels={"no_show": "No-show rate", "lead_bucket": "Booked how far ahead"}, title="Phone bookings made far ahead are the problem")
    fig.update_yaxes(tickformat=".0%")
    a.plotly_chart(fig, width="stretch")
    dep = f.groupby("department").no_show.mean().reset_index().sort_values("no_show")
    fig = px.bar(dep, x="no_show", y="department", orientation="h", labels={"no_show": "No-show rate"}, title="No-show by department")
    fig.update_xaxes(tickformat=".0%")
    b.plotly_chart(fig, width="stretch")
    st.markdown("**Phone bookings get no reminder; app bookings do.** That gap is a process fix - no AI needed.")

# ---- tab 3
model, auc = train_model(appt)
with tab3:
    st.caption(f"Model: gradient boosting trained on June-July, tested on August (AUC {auc:.2f}). It ranks bookings by no-show risk - it does not decide anything by itself.")
    left, right = st.columns([2, 1])
    with left:
        st.subheader("Daily schedule with risk flags")
        day = st.date_input("Day", value=pd.Timestamp("2026-08-18").date(), min_value=dmin, max_value=dmax, key="day")
        docsel = st.selectbox("Doctor", ["All"] + sorted(appt.doctor_id.unique()))
        thr = st.slider("Flag bookings with risk above", 0.10, 0.50, 0.18, 0.01, format="%.2f")
        s = appt[(appt.slot_date == pd.Timestamp(day)) & (appt.status != "cancelled")].copy()
        if docsel != "All":
            s = s[s.doctor_id == docsel]
        if s.empty:
            st.info("No bookings on that day.")
        else:
            s["risk"] = model.predict_proba(s[FEATS_CAT + FEATS_NUM])[:, 1]
            s["action"] = np.where(s.risk >= thr, "⚠ Confirm by call / consider backfill", "")
            show = s.sort_values(["slot_time", "doctor_id"])[["slot_time", "doctor_id", "department", "patient_id", "booking_channel",
                                                              "booking_lead_days", "visit_type", "risk", "action", "status"]]
            st.dataframe(show.style.format({"risk": "{:.0%}"}).background_gradient(subset=["risk"], cmap="Reds"),
                         width="stretch", hide_index=True)
            flagged = s[s.risk >= thr]
            st.write(f"**{len(flagged)}** of {len(s)} bookings flagged. Expected no-shows among them: **{flagged.risk.sum():.1f}**.")
    with right:
        st.subheader("Check a new booking")
        with st.form("what_if"):
            dsel = st.selectbox("Doctor", sorted(appt.doctor_id.unique()), key="wd")
            dep_of = docs.set_index("doctor_id").department[dsel]
            ch = st.selectbox("Booking channel", ["phone", "app", "walk_in"])
            lead = st.number_input("Days booked ahead", 0, 90, 20)
            vt = st.selectbox("Visit type", ["new", "follow_up"])
            age = st.selectbox("Age band", ["18-30", "31-45", "46-60", "60+"])
            dw = st.selectbox("Weekday", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"])
            hr = st.slider("Hour", 9, 16, 12)
            go = st.form_submit_button("Predict")
        if go:
            row = pd.DataFrame([{"doctor_id": dsel, "department": dep_of, "visit_type": vt, "booking_channel": ch,
                                 "patient_age_band": age, "dow": dw, "booking_lead_days": lead, "hour": hr}])
            p = model.predict_proba(row[FEATS_CAT + FEATS_NUM])[0, 1]
            st.metric("No-show risk", f"{p:.0%}")
            st.caption("Above ~18% (about twice the clinic average) → call to confirm." if p >= 0.18 else "Normal risk.")

# ---- tab 4
with tab4:
    m = appt[appt.status != "cancelled"]
    st.subheader("What would a reminder for phone bookings save?")
    app_rate = m[m.booking_channel == "app"].groupby("lead_bucket").no_show.mean()
    ph = m[m.booking_channel == "phone"].groupby("lead_bucket").no_show.agg(["size", "mean"])
    ph["app_rate"] = app_rate
    ph["avoided"] = ph["size"] * (ph["mean"] - ph["app_rate"])
    ph = ph.reindex(["0-7d", "8-14d", ">14d"])
    st.dataframe(ph.rename(columns={"size": "phone bookings", "mean": "phone no-show", "app_rate": "app no-show (with reminder)",
                                    "avoided": "no-shows avoided"}).round(3), width="stretch")
    tot = ph.avoided.sum()
    cm = docs.set_index("doctor_id").consult_minutes.mean()
    st.success(f"≈ **{tot:.0f}** phone no-shows avoided over 12 weeks (≈ {tot * cm / 60:.0f} doctor-hours back).")
    st.caption("Estimate assumes phone patients would respond like app patients. App users may differ - confirm with a pilot.")

    st.subheader("What would flagging the riskiest 20% of bookings catch? (August test set)")
    t = m[m.slot_date >= "2026-08-01"].copy()
    t["risk"] = model.predict_proba(t[FEATS_CAT + FEATS_NUM])[:, 1]
    top = t[t.risk >= t.risk.quantile(0.8)]
    a, b, c = st.columns(3)
    a.metric("No-show rate in flagged group", f"{top.no_show.mean():.0%}", f"vs {t.no_show.mean():.0%} overall", delta_color="off")
    b.metric("Share of all no-shows caught", f"{top.no_show.sum() / t.no_show.sum():.0%}")
    c.metric("Doctor-minutes to backfill", f"{int(top[top.no_show == 1].consult_minutes.sum()):,}")
    st.info("Where AI is NOT needed: Paediatrics D04's long wait (constant at every hour) and phone reminders (a simple rule).")

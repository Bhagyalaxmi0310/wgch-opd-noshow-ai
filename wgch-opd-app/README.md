# WGCH OPD Assistant

Dashboard for Western Ghats Clinic & Hospital's outpatient department. Reads appointments and doctors from the client's live system, shows idle consulting time and waits, explains no-show patterns, and scores bookings by no-show risk.

## Run
```
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env          # then put the real key in .env
streamlit run app.py
```
If the API is unreachable the app falls back to `appointments.csv` and `doctors.csv` placed next to `app.py` (or in `data/`).

# wgch-opd-noshow-ai
# wgch-opd-noshow-ai

Analysis of the outpatient department (OPD) at Western Ghats Clinic & Hospital, Hubballi. Doctors sit idle while patients still complain. This project finds out why, and shows where AI helps and where it does not.

## The problem

- **Doctors are idle, not overloaded.** Each doctor sees about 11 patients a day, using only 17 to 35 percent of an 8-hour day (average 24 percent).
- **No-shows are concentrated.** About 10 percent of bookings are no-shows. Phone bookings get no reminder and no-show 13.6 percent of the time, against 7.3 percent for app bookings. Phone bookings made more than 14 days ahead no-show 22.1 percent of the time.
- **Paediatrics D04 has a 52-minute average wait** against 18 for the other doctors, at every hour of the day.

## What I built

A notebook, `wgch_opd_analysis.ipynb`, that:

1. Reads appointments and doctors from the client's live API, with paging and a wait-and-retry on 503 errors. If the API is down it falls back to the CSV files.
2. Removes 28 duplicate rows (7,533 appointments remain).
3. Shows doctor utilisation, waiting times, and no-show patterns by channel, booking lead time and department.
4. Trains a gradient boosting model that ranks each booking by no-show risk.
5. Estimates the benefit of two actions.

## Results

| Action | Result |
|---|---|
| Flag the riskiest 20% of bookings | 19.3% no-show rate in the flagged group vs 8.7% overall; catches 44% of all no-shows |
| Send phone bookings the same reminder app bookings get | About 232 of 504 phone no-shows avoided over 12 weeks (estimate, needs a pilot) |

The model is a modest signal (AUC 0.67, trained on June to July and tested on August). It ranks bookings so staff can confirm by call or offer the slot to someone else. A person makes every decision, and nothing is cancelled automatically.

## Where AI is not needed

- **Phone reminders** are a simple rule, not a model.
- **D04's long wait** is constant at every hour, so it is an operations issue (start time or consult length), not a prediction problem.

## How to run

1. Open `wgch_opd_analysis.ipynb` in Google Colab or VS Code.
2. Provide the API key as `WGCH_API_KEY`: a Colab Secret, an environment variable, a `.env` file, or paste it when the notebook asks. The key is not stored in this repository.
3. Run all cells. The first cell prints whether data came from the live API or the CSV files.

Requirements: Python 3, pandas, numpy, scikit-learn, matplotlib, requests.

## Assumptions and limits

- Clinic hours are assumed to be 9:00 to 17:00, taken from the slot times.
- The data may be a sample of all OPD activity.
- The reminder saving assumes phone patients would respond like app patients, so it needs a pilot to confirm.
- The model sees only booking details, not patient history.

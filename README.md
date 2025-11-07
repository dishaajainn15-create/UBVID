
# Personal Loan Propensity — Streamlit App

**Deploy on Streamlit Cloud**
1. Create a new GitHub repo and upload these three files (and optionally `UniversalBank.csv`):
   - `app.py`
   - `requirements.txt`
   - `README.md`
2. Create a Streamlit app pointing to `app.py`.
3. In the app:
   - **EDA & Insights**: 5 advanced charts for actionable segmentation.
   - **Train & Evaluate**: Decision Tree, Random Forest, Gradient Boosted Trees with metrics, ROC, confusion matrices, and feature importances.
   - **Score New Data**: Upload a new CSV, get predictions, and download the scored file.

**Notes**
- The app auto-detects target `Personal Loan` / `Personal_Loan`. It does not require folders.
- It drops ID-like columns automatically for training.

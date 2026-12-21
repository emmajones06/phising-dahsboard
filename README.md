# Phishing Email Detection Dashboard

## Run locally

1. Open a terminal in this project folder.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Start Streamlit:

   ```bash
   streamlit run app.py
   ```

## Pages

- Upload Dataset
- Clean & Preprocess
- Exploratory Data Analysis
- Clustering
- Machine Learning Models
- Email Checker
- All Emails Tested

## Dataset handling

Upload a CSV from the **Upload Dataset** page. The dataset is stored in
`st.session_state` for the current Streamlit session and is available to
the other pages. It is not automatically written to disk.

The later pages are starter scaffolds. Connect them to the exact
preprocessing pipeline and saved models used in the coursework before
using them to generate predictions.

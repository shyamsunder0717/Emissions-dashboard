# 🌍 Emissions Dashboard — Streamlit + Gemini RAG Chat

This dashboard visualizes CO₂ emissions across countries, sectors, and years.  
It also includes a smart RAG-powered chat assistant capable of:

- Answering questions from the dataset  
- Retrieving emissions-related info from the web (Google Custom Search)  
- Generating explanations using Google's Gemini LLM  

---

## 🚀 Live App
👉 https://emissions-dashboard-gemini.streamlit.app/(https://emissions-dashboard-gemini.streamlit.app/)

---

## 📌 Features

### 📊 Dashboard
- Filter by year range, country, and sector  
- Line chart of global emissions over time  
- Sector breakdown for selected year  
- Top N emitting countries  
- Dataset summary + CSV download  

### 🤖 RAG Chat Assistant
- TF–IDF + cosine similarity for dataset retrieval  
- Optional **web grounding** via Google Custom Search  
- **Gemini** model for detailed natural-language answers  
- Local numeric question parser:
  - “Which sector emitted most?”
  - “Total emissions globally between X and Y”
  - “Growth in emissions by sector”

---

### Files:
- streamlit_app.py  -> The Streamlit dashboard (loads emissions_data.csv)
- requirements.txt  -> Python dependencies

## 🛠️ Run locally:

1. Create & activate virtual env (optional):
```bash
   python -m venv venv
   source venv/bin/activate   # Linux / Mac
   venv\Scripts\activate    # Windows PowerShell
```

2. Install dependencies:
```bash
   pip install -r requirements.txt
```

3. Set environment variables for optional features (do not paste keys into code):
```bash
   export GEMINI_API_KEY="YOUR_GEMINI_API_KEY"    # Linux / Mac
   export GOOGLE_API_KEY="YOUR_GOOGLE_API_KEY"
   export GOOGLE_CX="YOUR_CUSTOM_SEARCH_ENGINE_ID"
```

4. Run Streamlit:
```bash
   streamlit run streamlit_app.py
```

Notes:
- The app reads emissions_data.csv by default. Replace that file with your own CSV as needed.
- If you exposed any API key, revoke it and create a new one.

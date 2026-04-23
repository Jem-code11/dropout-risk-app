import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import datetime

# Configuration
st.set_page_config(page_title="Risque de décrochage", layout="wide")

@st.cache_resource
def load_pipeline():
    return joblib.load("model.pkl")

model = load_pipeline()

if "history" not in st.session_state:
    st.session_state.history = []

# --- INTERFACE ---
st.title("🎓 Prédiction du Risque de Décrochage")

tab1, tab2, tab3 = st.tabs(["🎯 Simulation", "📊 Graphique Radar", "📜 Historique"])

with tab1:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Paramètres Étudiant")
        grade = st.number_input("Note Moyenne (0-20)", 0.0, 20.0, 10.0)
        study = st.number_input("Temps d'étude journalier (0.0-5.0 h)", 0.0, 5.0, 2.0)
        absence = st.number_input("Taux d'absentéisme (0.0-0.5)", 0.0, 0.5, 0.2)
        
        # Feature Engineering identique au Notebook
        presence = 1 - absence
        global_score = (0.5 * grade) + (0.3 * study) + (0.2 * presence)

    with col2:
        st.subheader("Analyse de Risque")
        if st.button("Lancer l'analyse", use_container_width=True):
            # Préparation des données
            X_input = pd.DataFrame([[grade, absence, study, presence, global_score]], 
                                   columns=["average_grade", "absenteeism_rate", "study_time_hours", "presence", "global_score"])
            
            # Prédiction via le Pipeline (Normalisation auto + SVC)
            proba = model.predict_proba(X_input)[0][1] # Index 1 = Risque
            
            st.metric("Pourcentage de décrochage", f"{proba:.1%}")
            st.progress(proba)

            if proba > 0.5:
                st.error("### RISQUE ÉLEVÉ")
                res = "Élevé"
            else:
                st.success("### RISQUE FAIBLE")
                res = "Faible"

            # Recommandations
            st.divider()
            if grade < 10: st.info("**Soutien :** Tutorat académique recommandé.")
            if study < 2: st.info("**Étude :** Augmenter le temps de révision.")
            if absence > 0.15: st.info("**Absence :** Suivi d'assiduité nécessaire.")

            # Historique
            st.session_state.history.append({"Date": datetime.datetime.now().strftime("%H:%M"), "Note": grade, "Risque": res})
            st.session_state.radar = [grade*5, study*20, presence*100, global_score*5]

with tab2:
    if "radar" in st.session_state:
        categories = ['Note', 'Étude', 'Présence', 'Score Global']
        fig = go.Figure(go.Scatterpolar(r=st.session_state.radar, theta=categories, fill='toself'))
        fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])), showlegend=False)
        st.plotly_chart(fig)
    else:
        st.info("Faites une analyse pour voir le radar.")

with tab3:
    if st.session_state.history:
        st.table(pd.DataFrame(st.session_state.history))
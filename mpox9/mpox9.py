import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from collections import Counter
from io import BytesIO
from datetime import datetime
from fpdf import FPDF
from wordcloud import WordCloud
from util9 import analyze_sentiment, clean_text, fetch_tweets, detect_misinformation

st.set_page_config(
    page_title="Monkeypox Sentiment Analysis & Misinformation Dashboard",
    page_icon="🐵",
    layout="wide"
)
st.title("🐵 Monkeypox Sentiment Analysis & Misinformation Dashboard")

option = st.radio("📥 Choose Input Method", ["Upload CSV", "Fetch Live Tweets"])
df = None

if option == "Upload CSV":
    uploaded_file = st.file_uploader("📄 Upload CSV with 'tweet' column", type=["csv"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        if 'tweet' not in df.columns:
            st.error("❌ The uploaded CSV file does not contain a 'tweet' column.")
            df = None
        else:
            df["clean_text"] = df["tweet"].apply(clean_text)
            df[["sentiment", "polarity"]] = df["clean_text"].apply(lambda x: pd.Series(analyze_sentiment(x)))
            df["misinfo_flag"], df["misinfo_reason"] = zip(*df["clean_text"].apply(detect_misinformation))
            st.subheader("📝 Uploaded Tweets Preview")
            st.dataframe(df.head())

elif option == "Fetch Live Tweets":
    query = st.text_input("🔍 Enter keyword:", "monkeypox")
    count = st.slider("📊 Number of Tweets", 10, 100, 10)
    if st.button("Fetch & Analyze"):
        try:
            df = fetch_tweets(query, count)
            df["clean_text"] = df["tweet"].apply(clean_text)
            df[["sentiment", "polarity"]] = df["clean_text"].apply(lambda x: pd.Series(analyze_sentiment(x)))
            df["misinfo_flag"], df["misinfo_reason"] = zip(*df["clean_text"].apply(detect_misinformation))
            st.subheader("📝 Fetched Tweets Preview")
            st.dataframe(df.head())
        except Exception as e:
            st.error(str(e))
            df = None

if isinstance(df, pd.DataFrame) and not df.empty:
    st.subheader("📈 Sentiment Distribution")
    dist_df = df["sentiment"].value_counts().reset_index()
    dist_df.columns = ["sentiment", "count"]
    fig_dist = px.bar(
        dist_df,
        x="sentiment",
        y="count",
        color="sentiment",
        color_discrete_map={"Positive": "green", "Neutral": "blue", "Negative": "red"},
        labels={"count": "Number of Tweets", "sentiment": "Sentiment"}
    )
    st.plotly_chart(fig_dist, use_container_width=True)

    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df['day'] = df['date'].dt.date
        time_df = df.groupby(['day', 'sentiment']).size().reset_index(name='count')
        fig_time = px.line(
            time_df,
            x='day',
            y='count',
            color='sentiment',
            labels={"day": "Date", "count": "Number of Tweets"}
        )
        st.subheader("📅 Sentiment Over Time")
        st.plotly_chart(fig_time, use_container_width=True)

    st.subheader("🧠 Misinformation Summary")
    st.write(df["misinfo_reason"].value_counts())

    st.subheader("🛡️ Key Insights")
    total = len(df)
    misinfo_count = df["misinfo_flag"].sum()
    positive = df[df["sentiment"] == "Positive"].shape[0]
    negative = df[df["sentiment"] == "Negative"].shape[0]
    ratio = round((positive / (positive + negative)) * 100, 2) if (positive + negative) > 0 else 0
    avg_score = round(df["polarity"].mean(), 3)
    misinfo_rate = round(misinfo_count / total * 100, 2)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Tweets", total, help="Total number of tweets analyzed.")
    col2.metric("Flagged as Misinformation", misinfo_count, help="Tweets containing misinformation keywords.")
    col3.metric("Positive/Negative Ratio", f"{ratio}% Positive", help="Percentage of positive vs. negative tweets.")
    col4.metric("Average Sentiment Score", avg_score, help="Mean polarity score between -1 and 1.")
    col1, col2 = st.columns(2)
    col1.metric("Misinformation Rate", f"{misinfo_rate}%", help="Proportion of tweets flagged as misinformation.")

    with st.expander("ℹ️ Definitions of Key Insights Metrics"):
        st.markdown("- **Total Tweets**: Count of all tweets processed.")
        st.markdown("- **Flagged as Misinformation**: Tweets matched to misinformation keywords.")
        st.markdown("- **Positive/Negative Ratio**: Share of positive tweets vs negative tweets.")
        st.markdown("- **Average Sentiment Score**: Average polarity from -1 (negative) to +1 (positive).")
        st.markdown("- **Misinformation Rate**: Percentage of tweets flagged for misinformation.")

    st.subheader("🔠 Most Frequent Words")
    words = " ".join(df["clean_text"]).split()
    common_words = Counter(words).most_common(10)
    word_df = pd.DataFrame(common_words, columns=["Word", "Frequency"])
    st.dataframe(word_df)

    st.subheader("🌥 Word Cloud")
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(" ".join(words))
    fig_wc, ax_wc = plt.subplots(figsize=(10, 5))
    ax_wc.imshow(wordcloud, interpolation='bilinear')
    ax_wc.axis("off")
    st.pyplot(fig_wc)

    csv_data = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="💾 Download Analysis as CSV",
        data=csv_data,
        file_name=f"mpox_analysis_{datetime.now().date()}.csv",
        mime='text/csv'
    )

    # ✅ Only generate PDF on user click
    if st.button("📄 Generate PDF Report"):
        pdf_buffer = BytesIO()
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", 'B', 16)
        pdf.cell(0, 10, 'Monkeypox Analysis Report', ln=True, align='C')
        pdf.set_font("Arial", size=12)
        pdf.ln(5)
        pdf.cell(0, 10, f'Report Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}', ln=True)
        pdf.ln(5)
        pdf.cell(0, 10, f'Total Tweets: {total}', ln=True)
        pdf.cell(0, 10, f'Flagged Misinformation: {misinfo_count}', ln=True)
        pdf.cell(0, 10, f'Positive/Negative Ratio: {ratio}% Positive', ln=True)
        pdf.cell(0, 10, f'Misinformation Rate: {misinfo_rate}%', ln=True)
        pdf_buffer.write(pdf.output(dest='S').encode('latin-1'))
        pdf_buffer.seek(0)
        st.download_button(
            label="⬇️ Download PDF Report",
            data=pdf_buffer,
            file_name=f"mpox_report_{datetime.now().date()}.pdf",
            mime='application/pdf'
        )

    st.success("✅ Sentiment Analysis Completed!")

st.markdown("---")
st.markdown("*Developed for Public Health Sentiment Monitoring • By Paps*")

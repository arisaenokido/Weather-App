import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import timedelta
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import plotly.express as px
from sklearn.utils import resample
st.set_page_config(layout="wide")

# load data 
df = pd.read_csv("GlobalWeatherRepository.csv")
df['last_updated'] = pd.to_datetime(df['last_updated'])

locations = df['location_name'].unique()
tabs = st.tabs(["HOME", "MORE"])
#first tab
with tabs[0]:
    st.header("WELCOME TO THE BEST WEATHER WEBSITE EVER")
    #user input
    selected_location = st.selectbox("SELECT A LOCATION:", locations)
    city_data = df[df['location_name'] == selected_location]
    dates = city_data['last_updated'].dt.date.unique()
    selected_date = st.date_input("SELECT A DATE:", value=min(dates), min_value=min(dates), max_value=max(dates))
    date_data = city_data[city_data['last_updated'].dt.date == selected_date]

    if not date_data.empty:
        date_data['Hour'] = date_data['last_updated'].dt.strftime('%H:%M')

        col1, col2 = st.columns([3, 1])
        with col1:
            #vis form user input
            st.subheader(f"Hourly Temperature on {selected_date} in {selected_location}")
            plt.figure(figsize=(12, 5))
            plt.plot(date_data['Hour'], date_data['temperature_celsius'], color='orange', linewidth=2, marker='o')
            plt.xlabel("Hour")
            plt.ylabel("Temperature (°C)")
            plt.grid(True, linestyle='--', alpha=0.5)
            plt.xticks(rotation=45)
            st.pyplot(plt.gcf())
        with col2:
            #extras
            st.metric("Total Precipitation (mm)", f"{date_data['precip_mm'].sum():.2f}")
            st.metric("Avg Wind Speed (km/h)", f"{date_data['wind_kph'].mean():.2f}")
            st.metric("Avg Pressure (mb)", f"{date_data['pressure_mb'].mean():.0f}")
            st.image("/Users/arisaenokido/Desktop/PYTHON/LAST MAJOR/11machin-illo-articleLarge-v3.webp", width=300)
    else:
        st.warning("SORRY THERES NO DATA FOR THIS DATE!!!")
#second tab
with tabs[1]:
    st.header("MORE VISUALIZATIONS AT YOUR SERVICE")
    col1, col2 = st.columns([1, 2])
    with col1:
        selected_location = st.selectbox("CHOOSE A CITY", locations, key="analytics")
        minday = df['last_updated'].min().date()
        maxday = df['last_updated'].max().date()
        date_range = st.date_input("CHOOSE A DATE RANGE", [minday, maxday])
        mask = (
            (df['location_name'] == selected_location) &
            (df['last_updated'].dt.date >= date_range[0]) &
            (df['last_updated'].dt.date <= date_range[1])
        )
        filtered = df.loc[mask]
        st.write(filtered[['last_updated', 'temperature_celsius']].sort_values('last_updated'))
        
        end_date = df['last_updated'].max()
        start_date = end_date - timedelta(days=365)
        df_past_year = df[(df['last_updated'] >= start_date) & (df['last_updated'] <= end_date)].copy()
        df_past_year['Month'] = df_past_year['last_updated'].dt.month
        df_past_year['Hemisphere'] = df_past_year['latitude'].apply(lambda x: 'Northern' if x >= 0 else 'Southern')
        monthly = df_past_year.groupby(['Hemisphere', 'Month'])['temperature_celsius'].mean().reset_index()
        st.subheader("Monthly Average Temperature by Hemisphere")
        plt.figure(figsize=(10, 5))
        sns.lineplot(data=monthly, x='Month', y='temperature_celsius', hue='Hemisphere', marker='o')
        plt.title("Temperature by Hemisphere (Past Year)")
        plt.xticks(ticks=range(1, 13), labels=['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
        plt.ylabel("Temperature (°C)")
        plt.grid(True, linestyle='--', alpha=0.4)
        st.pyplot(plt.gcf())

    with col2:
        #sci kit
        df['Rain'] = (df['precip_mm'] > 5).astype(int)
        #clean missing values
        df = df.dropna(subset=['temperature_celsius', 'humidity', 'wind_kph'])

        df_majority = df[df.Rain == 0]
        df_minority = df[df.Rain == 1]
        # i used chat for this please dont cancel me my accuracy score was 1.00 and it was really sus...
        df_upsampled = resample(df_minority,replace=True, n_samples=len(df_majority),random_state=42)
        df_balanced = pd.concat([df_majority, df_upsampled])

        X = df_balanced[['temperature_celsius', 'humidity', 'wind_kph']]
        y = df_balanced['Rain']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = LogisticRegression()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        score = accuracy_score(y_test, y_pred)
        st.header(f"RAIN PREDICTOR!")
        st.write(f"Model Accuracy: {score:.2f}")
        
        #user inupt
        temp = st.slider("Temperature (°C)", int(X['temperature_celsius'].min()), int(X['temperature_celsius'].max()), 20)
        humidity = st.slider("Humidity (%)", 0, 100, 50)
        wind = st.slider("Wind Speed (km/h)", 0, 100, 10)
        user_input = [[temp, humidity, wind]]

        prediction = model.predict(user_input)[0]
        prob = model.predict_proba(user_input)[0][1]

        if prediction == 1:
            st.success(f"there is a high chance of rain (probability: {prob:.2f})")
        else:
            st.info(f"there is a low chance of rain (probability: {prob:.2f})")
                    
        #heatmap on map... heh...
        st.subheader("Hottest Temperatures Global Heatmap")
        df_map = df.dropna(subset=['latitude', 'longitude', 'temperature_celsius'])
        max_temps = df_map.groupby(['latitude', 'longitude'], as_index=False)['temperature_celsius'].max()
        fig = px.density_mapbox(max_temps, lat='latitude', lon='longitude', z='temperature_celsius', radius=20, center=dict(lat=10, lon=20), zoom=1,mapbox_style="carto-positron", color_continuous_scale="Reds")
        fig.update_layout(height=600, margin={"r":0,"t":40,"l":0,"b":0})
        st.plotly_chart(fig, use_container_width=True)
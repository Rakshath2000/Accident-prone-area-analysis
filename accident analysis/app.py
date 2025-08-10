import streamlit as st
import pandas as pd
import json
import plotly.express as px
import os
from pathlib import Path
import plotly.graph_objects as go
from datetime import datetime, timedelta
import folium
from streamlit_folium import folium_static
import calendar
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import numpy as np
from folium.plugins import HeatMap, MarkerCluster
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder
from statsmodels.tsa.seasonal import seasonal_decompose
from prophet import Prophet
import matplotlib.pyplot as plt
import base64

class AccidentDashboard:
    def __init__(self):
        st.set_page_config(page_title="Accident Analysis Dashboard", layout="wide")
        self.load_css()
        self.datasets = {}
        self.load_datasets()

    def load_css(self):
        css_file = os.path.join('static', 'css', 'style.css')
        if os.path.exists(css_file):
            with open(css_file) as f:
                st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

    def load_local_image(self, image_path):
        if os.path.exists(image_path):
            with open(image_path, "rb") as image_file:
                encoded_string = base64.b64encode(image_file.read()).decode()
            return f"data:image/jpeg;base64,{encoded_string}"
        return ""

    def load_datasets(self):
        dataset_path = Path('static/datasets')
        if dataset_path.exists():
            for file in dataset_path.glob('*'):
                if file.suffix in ['.csv', '.json']:
                    try:
                        if file.suffix == '.csv':
                            self.datasets[file.stem] = pd.read_csv(file)
                        else:
                            self.datasets[file.stem] = pd.read_json(file)
                    except Exception as e:
                        st.error(f"Error loading {file.name}: {str(e)}")
        else:
            st.error(f"Directory not found: {dataset_path}")

    def search_data(self, df, search_columns, search_term):
        if not search_term:
            return df
        
        mask = pd.Series(False, index=df.index)
        for column in search_columns:
            mask |= df[column].astype(str).str.contains(search_term, case=False, na=False)
        return df[mask]

    def display_dataset_info(self, df):
        st.write("### Dataset Information")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.write(f"Total Accidents: {df.shape[0]}")
        with col2:
            st.write(f"Features: {df.shape[1]}")
        with col3:
            st.write(f"Total Data Points: {df.size}")
        with col4:
            if 'Date' in df.columns:
                st.write(f"Date Range: {df['Date'].min()} to {df['Date'].max()}")

    def display_statistics(self, df):
        st.write("### Statistical Analysis")
        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
        if not numeric_cols.empty:
            stats = df[numeric_cols].describe()
            st.dataframe(stats)

    def create_visualization(self, df, chart_type, x_col, y_col, color_col=None):
        if chart_type == "Line":
            fig = px.line(df, x=x_col, y=y_col, color=color_col)
        elif chart_type == "Bar":
            fig = px.bar(df, x=x_col, y=y_col, color=color_col)
        elif chart_type == "Scatter":
            fig = px.scatter(df, x=x_col, y=y_col, color=color_col)
        elif chart_type == "Box":
            fig = px.box(df, x=x_col, y=y_col, color=color_col)
        elif chart_type == "Heatmap":
            fig = px.density_heatmap(df, x=x_col, y=y_col)
        else:
            return None

        fig.update_layout(
            title=f"{chart_type} Chart: {y_col} vs {x_col}",
            xaxis_title=x_col,
            yaxis_title=y_col
        )
        return fig

    def create_time_analysis(self, df):
        if 'Date' not in df.columns and 'Time' not in df.columns:
            st.warning("No date/time columns found in the dataset")
            return

        st.write("### ⏰ Time-based Analysis")
        
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            
            # Daily trend
            daily_accidents = df.groupby('Date').size().reset_index(name='count')
            fig_daily = px.line(daily_accidents, x='Date', y='count',
                              title='Daily Accident Trends')
            st.plotly_chart(fig_daily, use_container_width=True)

            # Monthly analysis
            df['Month'] = df['Date'].dt.month
            df['Month_Name'] = df['Date'].dt.month.apply(lambda x: calendar.month_name[x])
            monthly_accidents = df.groupby('Month_Name').size().reset_index(name='count')
            fig_monthly = px.bar(monthly_accidents, x='Month_Name', y='count',
                               title='Monthly Accident Distribution')
            st.plotly_chart(fig_monthly, use_container_width=True)

        if 'Time' in df.columns:
            df['Hour'] = pd.to_datetime(df['Time']).dt.hour
            hourly_accidents = df.groupby('Hour').size().reset_index(name='count')
            fig_hourly = px.line(hourly_accidents, x='Hour', y='count',
                                title='Hourly Accident Distribution')
            st.plotly_chart(fig_hourly, use_container_width=True)

    def create_severity_analysis(self, df):
        if 'Severity' not in df.columns:
            st.warning("No severity column found in the dataset")
            return

        st.write("### 🚨 Severity Analysis")
        
        # Severity distribution
        severity_dist = df['Severity'].value_counts()
        fig_severity = px.pie(values=severity_dist.values, 
                            names=severity_dist.index,
                            title='Accident Severity Distribution')
        st.plotly_chart(fig_severity, use_container_width=True)

        # Severity by other factors
        if st.checkbox("Show Severity Analysis by Other Factors"):
            factor_col = st.selectbox(
                "Select factor to analyze with severity",
                [col for col in df.columns if col != 'Severity']
            )
            
            severity_factor = pd.crosstab(df['Severity'], df[factor_col])
            fig_factor = px.bar(severity_factor, 
                              title=f'Severity Distribution by {factor_col}',
                              barmode='group')
            st.plotly_chart(fig_factor, use_container_width=True)

    def create_geographic_visualization(self, df):
        if 'Latitude' not in df.columns or 'Longitude' not in df.columns:
            st.warning("No geographic coordinates found in the dataset")
            return

        st.write("### 🗺️ Geographic Analysis")
        
        # Create base map
        center_lat = df['Latitude'].mean()
        center_lon = df['Longitude'].mean()
        m = folium.Map(location=[center_lat, center_lon], zoom_start=10)

        # Add accident markers
        for idx, row in df.iterrows():
            severity_color = {
                1: 'green',
                2: 'yellow',
                3: 'orange',
                4: 'red'
            }.get(row.get('Severity', 1), 'blue')

            folium.CircleMarker(
                location=[row['Latitude'], row['Longitude']],
                radius=5,
                color=severity_color,
                fill=True,
                popup=f"Severity: {row.get('Severity', 'N/A')}"
            ).add_to(m)

        folium_static(m)

    def create_weather_analysis(self, df):
        st.write("### 🌤️ Weather Analysis")
        
        weather_cols = [col for col in df.columns if any(
            term in col.lower() for term in 
            ['weather', 'temperature', 'visibility', 'wind', 'precipitation', 'rain', 'snow']
        )]
        
        if not weather_cols:
            st.warning("No weather-related columns found in the dataset")
            return

        # Weather condition distribution
        if 'Weather_Condition' in df.columns:
            weather_dist = df['Weather_Condition'].value_counts().head(10)
            fig_weather = px.bar(
                x=weather_dist.index, 
                y=weather_dist.values,
                title='Top 10 Weather Conditions During Accidents'
            )
            st.plotly_chart(fig_weather, use_container_width=True)

        # Weather correlation with severity
        if 'Severity' in df.columns:
            weather_severity = pd.crosstab(
                df['Weather_Condition'], 
                df['Severity']
            ).head(10)
            fig_weather_sev = px.bar(
                weather_severity,
                title='Weather Conditions vs Severity',
                barmode='group'
            )
            st.plotly_chart(fig_weather_sev, use_container_width=True)

        # Temperature analysis if available
        temp_cols = [col for col in df.columns if 'temperature' in col.lower()]
        if temp_cols:
            temp_col = temp_cols[0]
            fig_temp = px.histogram(
                df, 
                x=temp_col,
                title=f'Temperature Distribution during Accidents'
            )
            st.plotly_chart(fig_temp, use_container_width=True)

    def enhance_geographic_visualization(self, df):
        if 'Latitude' not in df.columns or 'Longitude' not in df.columns:
            return

        st.write("### 🗺️ Enhanced Geographic Analysis")
        
        viz_type = st.radio(
            "Select visualization type",
            ["Markers", "Heatmap", "Clustered Markers"]
        )

        center_lat = df['Latitude'].mean()
        center_lon = df['Longitude'].mean()
        m = folium.Map(location=[center_lat, center_lon], zoom_start=10)

        if viz_type == "Markers":
            for idx, row in df.iterrows():
                severity_color = {
                    1: 'green', 2: 'yellow',
                    3: 'orange', 4: 'red'
                }.get(row.get('Severity', 1), 'blue')

                popup_text = f"""
                    Severity: {row.get('Severity', 'N/A')}<br>
                    Date: {row.get('Date', 'N/A')}<br>
                    Weather: {row.get('Weather_Condition', 'N/A')}
                """

                folium.CircleMarker(
                    location=[row['Latitude'], row['Longitude']],
                    radius=5,
                    color=severity_color,
                    fill=True,
                    popup=popup_text
                ).add_to(m)

        elif viz_type == "Heatmap":
            heat_data = df[['Latitude', 'Longitude']].values.tolist()
            HeatMap(heat_data).add_to(m)

        else:  # Clustered Markers
            marker_cluster = MarkerCluster().add_to(m)
            for idx, row in df.iterrows():
                folium.Marker(
                    location=[row['Latitude'], row['Longitude']],
                    popup=f"Severity: {row.get('Severity', 'N/A')}"
                ).add_to(marker_cluster)

        folium_static(m)

    def create_predictive_analysis(self, df):
        st.write("### 🔮 Predictive Analysis")

        if 'Severity' not in df.columns:
            st.warning("Severity column required for predictive analysis")
            return

        # Select features for prediction
        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
        categorical_cols = df.select_dtypes(include=['object']).columns

        st.write("#### Feature Selection")
        selected_numeric = st.multiselect(
            "Select numeric features",
            options=numeric_cols,
            default=list(numeric_cols)[:3]
        )

        selected_categorical = st.multiselect(
            "Select categorical features",
            options=categorical_cols,
            default=list(categorical_cols)[:2]
        )

        if st.button("Run Prediction Model"):
            # Prepare features
            X = df[selected_numeric].copy()
            
            # Handle categorical variables
            for col in selected_categorical:
                dummies = pd.get_dummies(df[col], prefix=col)
                X = pd.concat([X, dummies], axis=1)

            y = df['Severity']

            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

            # Train model
            with st.spinner("Training model..."):
                model = RandomForestClassifier(n_estimators=100, random_state=42)
                model.fit(X_train, y_train)
                
                # Model performance
                train_score = model.score(X_train, y_train)
                test_score = model.score(X_test, y_test)
                
                st.write("#### Model Performance")
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Training Accuracy", f"{train_score:.2%}")
                with col2:
                    st.metric("Testing Accuracy", f"{test_score:.2%}")

                # Feature importance
                feature_importance = pd.DataFrame({
                    'feature': X.columns,
                    'importance': model.feature_importances_
                }).sort_values('importance', ascending=False)

                st.write("#### Feature Importance")
                fig_importance = px.bar(
                    feature_importance.head(10),
                    x='importance',
                    y='feature',
                    orientation='h',
                    title='Top 10 Most Important Features'
                )
                st.plotly_chart(fig_importance, use_container_width=True)

    def create_trend_analysis(self, df):
        st.write("### 📈 Trend Analysis and Forecasting")
        
        if 'Date' not in df.columns:
            st.warning("Date column required for trend analysis")
            return

        df['Date'] = pd.to_datetime(df['Date'])
        daily_counts = df.groupby('Date').size().reset_index(name='count')
        daily_counts = daily_counts.set_index('Date')

        # Trend Decomposition
        st.write("#### Trend Decomposition")
        try:
            decomposition = seasonal_decompose(daily_counts['count'], period=30)
            
            fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(12, 10))
            decomposition.observed.plot(ax=ax1)
            ax1.set_title('Observed')
            decomposition.trend.plot(ax=ax2)
            ax2.set_title('Trend')
            decomposition.seasonal.plot(ax=ax3)
            ax3.set_title('Seasonal')
            decomposition.resid.plot(ax=ax4)
            ax4.set_title('Residual')
            plt.tight_layout()
            st.pyplot(fig)
        except Exception as e:
            st.warning(f"Could not perform trend decomposition: {str(e)}")

        # Simple forecasting using moving average
        st.write("#### Simple Forecasting")
        if st.button("Generate Forecast"):
            with st.spinner("Generating forecast..."):
                # Calculate moving averages
                ma7 = daily_counts['count'].rolling(window=7).mean()
                ma30 = daily_counts['count'].rolling(window=30).mean()
                
                # Create forecast plot
                fig, ax = plt.subplots(figsize=(12, 6))
                ax.plot(daily_counts.index, daily_counts['count'], label='Actual', alpha=0.5)
                ax.plot(daily_counts.index, ma7, label='7-day Moving Average')
                ax.plot(daily_counts.index, ma30, label='30-day Moving Average')
                
                plt.title('Accident Trends and Moving Averages')
                plt.legend()
                plt.xticks(rotation=45)
                plt.tight_layout()
                st.pyplot(fig)

                # Show basic statistics
                st.write("#### Trend Statistics")
                recent_trend = daily_counts['count'].tail(30).mean()
                overall_trend = daily_counts['count'].mean()
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Recent 30-day Average", f"{recent_trend:.1f}")
                with col2:
                    st.metric("Overall Average", f"{overall_trend:.1f}", 
                             f"{((recent_trend - overall_trend)/overall_trend)*100:.1f}%")

    def enhanced_predictive_analysis(self, df):
        st.write("### 🔮 Enhanced Predictive Analysis")

        if 'Severity' not in df.columns:
            st.warning("Severity column required for predictive analysis")
            return

        # Model Selection
        model_type = st.selectbox(
            "Select Machine Learning Model",
            ["Random Forest", "Logistic Regression", "Support Vector Machine"]
        )

        # Feature Selection and Processing
        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
        categorical_cols = df.select_dtypes(include=['object']).columns

        selected_numeric = st.multiselect(
            "Select numeric features",
            options=numeric_cols,
            default=list(numeric_cols)[:3]
        )

        selected_categorical = st.multiselect(
            "Select categorical features",
            options=categorical_cols,
            default=list(categorical_cols)[:2]
        )

        if st.button("Run Advanced Analysis"):
            # Prepare features
            X = df[selected_numeric].copy()
            
            # Handle categorical variables with Label Encoding
            label_encoders = {}
            for col in selected_categorical:
                le = LabelEncoder()
                encoded_col = le.fit_transform(df[col].astype(str))
                X[col] = encoded_col
                label_encoders[col] = le

            y = df['Severity']

            # Split and scale data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            # Model training and evaluation
            with st.spinner("Training model..."):
                if model_type == "Random Forest":
                    model = RandomForestClassifier(n_estimators=100, random_state=42)
                elif model_type == "Logistic Regression":
                    model = LogisticRegression(max_iter=1000)
                else:
                    model = SVC(probability=True)

                model.fit(X_train_scaled, y_train)
                
                # Model performance metrics
                train_score = model.score(X_train_scaled, y_train)
                test_score = model.score(X_test_scaled, y_test)
                
                y_pred = model.predict(X_test_scaled)
                
                # Display results
                st.write("#### Model Performance")
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Training Accuracy", f"{train_score:.2%}")
                with col2:
                    st.metric("Testing Accuracy", f"{test_score:.2%}")

                # Confusion Matrix
                st.write("#### Confusion Matrix")
                cm = confusion_matrix(y_test, y_pred)
                fig_cm = px.imshow(cm, 
                                 labels=dict(x="Predicted", y="Actual"),
                                 text=cm,
                                 aspect="auto")
                st.plotly_chart(fig_cm)

                # Classification Report
                st.write("#### Detailed Classification Report")
                report = classification_report(y_test, y_pred)
                st.text(report)

                # Feature Importance (for Random Forest)
                if model_type == "Random Forest":
                    feature_importance = pd.DataFrame({
                        'feature': X.columns,
                        'importance': model.feature_importances_
                    }).sort_values('importance', ascending=False)

                    st.write("#### Feature Importance")
                    fig_importance = px.bar(
                        feature_importance,
                        x='importance',
                        y='feature',
                        orientation='h',
                        title='Feature Importance Ranking'
                    )
                    st.plotly_chart(fig_importance)

    def run(self):
        st.title("🚗 Accident Analysis Dashboard")
        st.markdown("### Analyze and Visualize Accident Data")

        if not self.datasets:
            st.error("No datasets found in the 'static/datasets' folder!")
            return

        # Sidebar controls
        st.sidebar.header("📊 Analysis Controls")
        selected_dataset = st.sidebar.selectbox(
            "Select Dataset",
            options=list(self.datasets.keys())
        )

        df = self.datasets[selected_dataset]

        # Advanced Search Section
        st.write("### 🔍 Advanced Search")
        search_cols = st.multiselect(
            "Select columns to search",
            options=df.columns.tolist(),
            default=df.columns.tolist()[:3]  # Default first 3 columns
        )
        
        col1, col2 = st.columns([3, 1])
        with col1:
            search_term = st.text_input("Search term (searches across selected columns)")
        with col2:
            case_sensitive = st.checkbox("Case sensitive", False)

        if search_term:
            df = self.search_data(df, search_cols, search_term)
            st.write(f"Found {len(df)} matching records")

        # Dataset info and statistics
        self.display_dataset_info(df)
        self.display_statistics(df)

        # Advanced Filtering
        st.write("### 🎯 Data Filtering")
        filter_cols = st.multiselect(
            "Select columns to filter",
            options=df.columns.tolist(),
            default=[]
        )

        filtered_df = df.copy()
        for col in filter_cols:
            if df[col].dtype in ['float64', 'int64']:
                min_val = float(df[col].min())
                max_val = float(df[col].max())
                filter_range = st.slider(
                    f"Filter {col}",
                    min_val, max_val,
                    (min_val, max_val)
                )
                filtered_df = filtered_df[
                    (filtered_df[col] >= filter_range[0]) & 
                    (filtered_df[col] <= filter_range[1])
                ]
            else:
                unique_values = df[col].unique()
                selected_values = st.multiselect(
                    f"Select values for {col}",
                    options=unique_values,
                    default=unique_values
                )
                filtered_df = filtered_df[filtered_df[col].isin(selected_values)]

        df = filtered_df

        # Visualization
        st.write("### 📈 Visualization")
        col1, col2 = st.columns(2)
        with col1:
            chart_type = st.selectbox(
                "Select Chart Type",
                ["Line", "Bar", "Scatter", "Box", "Heatmap"]
            )
            x_column = st.selectbox("Select X-axis", df.columns)
        with col2:
            y_column = st.selectbox("Select Y-axis", df.columns)
            color_column = st.selectbox("Select Color Column (optional)", 
                                      ["None"] + list(df.columns))

        color_col = None if color_column == "None" else color_column
        fig = self.create_visualization(df, chart_type, x_column, y_column, color_col)
        if fig:
            st.plotly_chart(fig, use_container_width=True)

        # Data Table with Column Selection
        st.write("### 📋 Data Table")
        display_cols = st.multiselect(
            "Select columns to display",
            options=df.columns.tolist(),
            default=df.columns.tolist()
        )
        st.dataframe(df[display_cols])

        # Update tabs to include new analyses
        tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
            "Basic Analysis", 
            "Time Analysis",
            "Trend & Forecast",
            "Severity Analysis", 
            "Geographic Analysis",
            "Weather Analysis", 
            "Predictive Analysis"
        ])
        
        with tab1:
            # Basic Analysis is always visible as it shows the data table and basic visualizations
            pass  # Basic analysis is already shown above

        with tab2:
            if 'Date' in df.columns or 'Time' in df.columns:
                self.create_time_analysis(df)
            else:
                st.info("🔜 Coming Soon! This analysis requires Date/Time data.")

        with tab3:
            if 'Date' in df.columns:
                self.create_trend_analysis(df)
            else:
                st.info("🔜 Coming Soon! This analysis requires Date data.")

        with tab4:
            if 'Severity' in df.columns:
                self.create_severity_analysis(df)
            else:
                st.info("🔜 Coming Soon! This analysis requires Severity data.")

        with tab5:
            if 'Latitude' in df.columns and 'Longitude' in df.columns:
                self.enhance_geographic_visualization(df)
            else:
                st.info("🔜 Coming Soon! This analysis requires geographic coordinates (Latitude/Longitude).")

        with tab6:
            weather_cols = [col for col in df.columns if any(
                term in col.lower() for term in 
                ['weather', 'temperature', 'visibility', 'wind', 'precipitation', 'rain', 'snow']
            )]
            if weather_cols:
                self.create_weather_analysis(df)
            else:
                st.info("🔜 Coming Soon! This analysis requires weather-related data.")

        with tab7:
            if 'Severity' in df.columns and len(df) > 100:  # Ensure enough data for prediction
                self.enhanced_predictive_analysis(df)
            else:
                st.info("🔜 Coming Soon! This analysis requires Severity data and sufficient records.")

        # Export Options
        st.write("### 💾 Export Data")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Export to CSV"):
                csv = df.to_csv(index=False)
                st.download_button(
                    label="Download CSV",
                    data=csv,
                    file_name=f"accident_analysis_{selected_dataset}.csv",
                    mime="text/csv"
                )
        with col2:
            if st.button("Export to JSON"):
                json_str = df.to_json(orient="records")
                st.download_button(
                    label="Download JSON",
                    data=json_str,
                    file_name=f"accident_analysis_{selected_dataset}.json",
                    mime="application/json"
                )

if __name__ == "__main__":
    dashboard = AccidentDashboard()
    dashboard.run() 
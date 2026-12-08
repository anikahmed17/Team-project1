import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(layout='wide', page_title='Air Quality Analytics')

@st.cache_data
def load_data():
    df = pd.read_csv('processed_data.csv', parse_dates=['datetime'], index_col='datetime')
    return df.sort_index()

try:
    df = load_data()
except Exception as e:
    st.error(f"Error loading processed_data.csv: {e}")
    st.stop()

POLL_ALL = ['SO2', 'NO', 'NO2', 'NOX', 'CO', 'CO 8hr', 'O3', 'O3 8hr', 'PM2.5', 'PM10']
MET_ALL = ['Wind Speed', 'Wind Dir', 'Temperature', 'RH', 'Solar Rad', 'BP', 'Rain', 'V Wind Speed']
POLL = [c for c in POLL_ALL if c in df.columns]
MET = [c for c in MET_ALL if c in df.columns]
NUM = POLL + MET
SEASONS = [s for s in ['Winter', 'Spring', 'Summer', 'Autumn'] if s in df['season'].unique()]
DIRS = ['N','NNE','NE','ENE','E','ESE','SE','SSE','S','SSW','SW','WSW','W','WNW','NW','NNW']
WHO = {'PM2.5': 15, 'PM10': 45, 'NO2': 25, 'SO2': 40}
DEFAULT_FOCUS = 'PM2.5' if 'PM2.5' in POLL else POLL[0]

st.title('🌫️ Air Quality Analytics Dashboard')
st.write(f"{len(df):,} records  |  {df.index.min():%d %b %Y} to {df.index.max():%d %b %Y}")

# Sidebar Controls
st.sidebar.header('Filter Options')
start_date = st.sidebar.date_input('Start Date', df.index.min().date())
end_date = st.sidebar.date_input('End Date', df.index.max().date())
selected_pols = st.sidebar.multiselect('Pollutants (trend chart)', POLL, default=[DEFAULT_FOCUS])
focus_pol = st.sidebar.selectbox('Focus Pollutant', POLL, index=POLL.index(DEFAULT_FOCUS))
selected_seasons = st.sidebar.multiselect('Seasons', SEASONS, default=SEASONS)

agg_choice = st.sidebar.selectbox('Aggregation', ['Raw', 'Daily Mean', 'Weekly Mean', 'Monthly Mean'], index=1)
agg_map = {'Raw': 'raw', 'Daily Mean': 'D', 'Weekly Mean': 'W', 'Monthly Mean': 'MS'}
agg = agg_map[agg_choice]

# Filter Data
d = df.loc[str(start_date):str(end_date)]
if selected_seasons:
    d = d[d['season'].isin(selected_seasons)]

if d.empty or d[focus_pol].dropna().empty:
    st.warning("No data available for the selected filters.")
    st.stop()

# KPIs
s = d[focus_pol].dropna()
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric(f"Mean {focus_pol}", f"{s.mean():.1f}")
col2.metric("Median", f"{s.median():.1f}")
col3.metric("95th Percentile", f"{s.quantile(.95):.1f}")
col4.metric("Maximum", f"{s.max():.1f}")
col5.metric("Data Coverage", f"{d[focus_pol].notna().mean() * 100:.1f}%")

# Main Trend Chart
st.subheader("Trend Analysis")
pols_to_plot = selected_pols if selected_pols else [focus_pol]
if agg == 'raw':
    r = d[pols_to_plot]
else:
    r = d[pols_to_plot].resample(agg).mean()

fig_ts = px.line(r.reset_index(), x='datetime', y=pols_to_plot, title=f"{agg_choice} Trends")
fig_ts.update_layout(legend_title_text="", yaxis_title="Concentration", hovermode="x unified")
st.plotly_chart(fig_ts, use_container_width=True)

# Diurnal & Seasonal Panels
col_left, col_right = st.columns(2)

with col_left:
    # Diurnal
    tmp = d[[focus_pol, 'hour', 'is_weekend']].copy()
    tmp['Day type'] = np.where(tmp['is_weekend'] == 1, 'Weekend', 'Weekday')
    g = tmp.groupby(['hour', 'Day type'], as_index=False)[focus_pol].mean()
    fig_diurnal = px.line(g, x='hour', y=focus_pol, color='Day type', markers=True, title=f"{focus_pol} - Diurnal Profile")
    st.plotly_chart(fig_diurnal, use_container_width=True)

    # Seasonal
    fig_season = px.box(d.dropna(subset=[focus_pol]), x='season', y=focus_pol, color='season', points=False,
                        category_orders={'season': SEASONS}, title=f"{focus_pol} by Season")
    st.plotly_chart(fig_season, use_container_width=True)

with col_right:
    # Hour x Month Heatmap
    pv = d.pivot_table(index='hour', columns='month', values=focus_pol, aggfunc='mean')
    fig_heat = px.imshow(pv, aspect='auto', color_continuous_scale='YlOrRd',
                         labels=dict(x='Month', y='Hour', color=focus_pol), title=f"{focus_pol} - Hour x Month")
    st.plotly_chart(fig_heat, use_container_width=True)

    # Distribution
    fig_hist = px.histogram(d, x=focus_pol, nbins=60, marginal='box', title=f"{focus_pol} - Distribution")
    st.plotly_chart(fig_hist, use_container_width=True)

# Correlations & Wind Roses
st.subheader("Meteorological & Advanced Analyses")
col_bl, col_br = st.columns(2)

with col_bl:
    fig_corr = px.imshow(d[NUM].corr(), text_auto='.2f', zmin=-1, zmax=1, aspect='auto',
                         color_continuous_scale='RdBu_r', title='Pearson Correlation Matrix')
    st.plotly_chart(fig_corr, use_container_width=True)

with col_br:
    if {'Wind Dir', 'Wind Speed'} <= set(d.columns):
        w = d[['Wind Dir', 'Wind Speed', focus_pol]].dropna().copy()
        if not w.empty:
            w['dir'] = (((w['Wind Dir'] + 11.25) % 360) // 22.5).astype(int).map(dict(enumerate(DIRS)))
            w['speed'] = pd.cut(w['Wind Speed'], [0, 1, 2, 3, 5, 8, 100],
                                labels=['0-1', '1-2', '2-3', '3-5', '5-8', '>8'], include_lowest=True)
            fq = w.groupby(['dir', 'speed'], observed=False).size().reset_index(name='n')
            fq['% of time'] = fq['n'] / fq['n'].sum() * 100
            fig_wf = px.bar_polar(fq, r='% of time', theta='dir', color='speed', category_orders={'dir': DIRS},
                                  color_discrete_sequence=px.colors.sequential.Plasma_r, title='Wind Rose')
            fig_wf.update_polars(angularaxis=dict(direction='clockwise', rotation=90))
            st.plotly_chart(fig_wf, use_container_width=True)
        else:
            st.info("No Wind data available for selected period.")
    else:
        st.info("Wind Data columns missing.")

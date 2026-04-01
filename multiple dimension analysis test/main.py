import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from scipy.ndimage import gaussian_filter

# --- 1. FETCH MARKET DATA ---
ticker = "AUDUSD=X" 
print(f"Fetching 80 days of hourly data for {ticker}...")

# yfinance allows 1h interval data for up to 730 days
df = yf.download(ticker, period="80d", interval="1h", progress=False)

# Ensure we just have a flat dataframe (handles newer yfinance versions)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.droplevel(1)

# --- 2. DATA PROCESSING (The Quant Math) ---
print("Structuring the 3D grid...")
# Extract the date and the hour for our X and Y axes
df['Date'] = df.index.date
df['Hour'] = df.index.hour

# To compare days side-by-side, we must normalize the price.
# We calculate the % change from the START of each specific day.
first_prices = df.groupby('Date')['Open'].transform('first')
df['Relative_Price'] = ((df['Close'] - first_prices) / first_prices) * 100

# Pivot the data: Rows = Days, Columns = Hours of the day
# This creates the exact 2D grid needed for a 3D surface
pivot_df = df.pivot_table(values='Relative_Price', index='Date', columns='Hour')

# Clean the data: Drop empty weekend days and fill any missing hourly gaps
pivot_df = pivot_df.dropna(thresh=10).ffill(axis=1).bfill(axis=1)

# --- 3. PREPARE THE MESH ---
x_hours = pivot_df.columns.values
y_days = np.arange(len(pivot_df)) # Day index (0 to N)
z_prices = pivot_df.values

# Apply the Gaussian Filter to smooth the mesh
# A sigma of 0.8 smooths out the noise while keeping the main price trends
z_smoothed = gaussian_filter(z_prices, sigma=0.8)

# --- 4. AESTHETIC 3D RENDER ---
print("Generating the mesh...")
fig = go.Figure(data=[go.Surface(
    z=z_smoothed,
    x=x_hours,
    y=y_days,
    colorscale='Cyan', # Deep blue to bright cyan looks very clean for price action
    showscale=False,
    
    # Lighting to make the mesh look like a physical object
    lighting=dict(ambient=0.5, diffuse=0.8, specular=0.5, roughness=0.4),
    
    # We leave the contours ON for the X and Y axis to create the "Mesh" look
    contours=dict(
        x=dict(show=True, color='rgba(255,255,255,0.1)', width=1),
        y=dict(show=True, color='rgba(255,255,255,0.1)', width=1),
        z=dict(highlight=False)
    )
)])

# --- 5. UI POLISH ---
bg_color = '#080808'
grid_color = 'rgba(255, 255, 255, 0.05)'

axis_template = dict(
    backgroundcolor="rgba(0,0,0,0)", 
    gridcolor=grid_color,
    zerolinecolor=grid_color,
    color='white',
    title_font=dict(size=14, color='rgba(255,255,255,0.6)')
)

fig.update_layout(
    title=dict(
        text=f'<b>INTRADAY PRICE ACTION MESH</b><br>{ticker} | Relative % Change from Daily Open',
        font=dict(size=18, color='#00e5ff'),
        x=0.5, y=0.92
    ),
    paper_bgcolor=bg_color, plot_bgcolor=bg_color,
    margin=dict(l=0, r=0, b=0, t=80),
    
    scene=dict(
        xaxis=dict(title='Hour of Day (UTC)', **axis_template),
        yaxis=dict(title='Days Ago', **axis_template),
        zaxis=dict(title='Price Change (%)', **axis_template),
        camera=dict(eye=dict(x=1.8, y=-1.8, z=0.8))
    )
)

filename = "market_data_mesh.html"
fig.write_html(filename)
print(f"Success! Open '{filename}' to view the interactive mesh.")
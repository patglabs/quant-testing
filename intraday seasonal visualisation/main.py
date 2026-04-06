import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from scipy.ndimage import gaussian_filter

# --- 1. FETCH MARKET DATA ---
ticker = "AUDUSD=X" 
print(f"Fetching 80 days of hourly data for {ticker}...")

df = yf.download(ticker, period="80d", interval="1h", progress=False)

if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.droplevel(1)

# --- 2. DATA PROCESSING (Price & Volume Proxy) ---
print("Structuring the 3D grid and Activity maps...")
df['Date'] = df.index.date
df['Hour'] = df.index.hour

# Price Matrix (Z-Axis)
first_prices = df.groupby('Date')['Open'].transform('first')
df['Relative_Price'] = ((df['Close'] - first_prices) / first_prices) * 100
pivot_price = df.pivot_table(values='Relative_Price', index='Date', columns='Hour')
pivot_price = pivot_price.dropna(thresh=10).ffill(axis=1).bfill(axis=1)

# THE FIX: Create a "Proxy Volume" (Volatility = High - Low) 
# Since yfinance Forex volume is always 0, this gives us the actual market activity.
df['Proxy_Volume'] = df['High'] - df['Low']
pivot_vol = df.pivot_table(values='Proxy_Volume', index='Date', columns='Hour')
pivot_vol = pivot_vol.dropna(thresh=10).ffill(axis=1).bfill(axis=1)

# --- 3. PREPARE & SMOOTH THE MESH ---
x_hours = pivot_price.columns.values
y_days = np.arange(len(pivot_price)) 

z_prices = pivot_price.values
v_volumes = pivot_vol.values

# Smooth the physical geometry (Price)
z_smoothed = gaussian_filter(z_prices, sigma=0.8)

# Clip the proxy volume to isolate the "normal" variance, ignoring crazy news spikes
vol_min = np.percentile(v_volumes, 5)
vol_max = np.percentile(v_volumes, 95)

v_clipped = np.clip(v_volumes, a_min=vol_min, a_max=vol_max)
v_smoothed = gaussian_filter(v_clipped, sigma=0.5)

c_min_val = np.min(v_smoothed)
c_max_val = np.max(v_smoothed)

# --- 4. AESTHETIC 4D RENDER ---
print("Generating the mesh...")
fig = go.Figure(data=[go.Surface(
    z=z_smoothed,
    surfacecolor=v_smoothed, 
    
    # Force Plotly to use the bounds of our new Proxy Volume
    cmin=c_min_val,
    cmax=c_max_val,
    
    x=x_hours,
    y=y_days,
    
    colorscale=[
        [0.0, '#0d0887'], # Low Activity (Dark Blue)
        [0.5, '#cc4778'], # Mid Activity (Magenta)
        [1.0, '#f0f921']  # High Activity (Neon Yellow)
    ],
    showscale=False, 
    
    # Matte clay lighting (low specular, high roughness)
    lighting=dict(ambient=0.7, diffuse=0.9, specular=0.1, roughness=0.9),
    
    contours=dict(
        x=dict(show=True, color='rgba(255,255,255,0.15)', width=1),
        y=dict(show=True, color='rgba(255,255,255,0.15)', width=1),
        z=dict(highlight=False)
    )
)])

# --- 5. UI & ASPECT RATIO POLISH ---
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
        text=f'<b>4D INTRADAY MESH</b><br>{ticker} | Height = Price Change | <span style="color:#f0f921">Color = Volatility (Proxy Vol)</span>',
        font=dict(size=18, color='white'),
        x=0.5, y=0.92
    ),
    paper_bgcolor=bg_color, plot_bgcolor=bg_color,
    margin=dict(l=0, r=0, b=0, t=80),
    
    scene=dict(
        xaxis=dict(title='Hour of Day (UTC)', **axis_template),
        yaxis=dict(title='Days Ago', **axis_template),
        zaxis=dict(title='Price Change (%)', **axis_template),
        
        aspectmode='manual',
        aspectratio=dict(x=1.2, y=3.0, z=0.4),
        
        camera=dict(eye=dict(x=2.2, y=-2.5, z=0.8))
    )
)

filename = "4d_market_mesh_proxy_vol.html"
fig.write_html(filename)
print(f"Success! Open '{filename}' to view the interactive 4D mesh.")
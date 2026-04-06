import numpy as np
import plotly.graph_objects as go
from scipy.ndimage import gaussian_filter

# --- 1. SETTINGS (Variable Returns) ---
starting_balance = 1000
num_trades = 100
num_simulations = 5000 
win_rate = 0.60  

# Instead of fixed numbers, we use Average (Mean) and Variance (Standard Deviation)
avg_win = 18.0
win_std = 4.0   # Most wins will be between $14 and $22

avg_loss = 20.0
loss_std = 4.0  # Most losses will be between -$17 and -$23

print("Running variable simulations...")

# --- 2. THE SIMULATION ---
all_curves = []
for _ in range(num_simulations):
    # Determine Win (1) or Loss (0)
    outcomes = np.random.choice([1, 0], size=num_trades, p=[win_rate, 1-win_rate])
    
    # Generate arrays of variable wins and variable losses
    random_wins = np.random.normal(loc=avg_win, scale=win_std, size=num_trades)
    random_losses = np.random.normal(loc=-avg_loss, scale=loss_std, size=num_trades)
    
    # Apply the correct return based on the outcome
    returns = np.where(outcomes == 1, random_wins, random_losses)
    
    equity_curve = np.cumsum(returns) + starting_balance
    all_curves.append(equity_curve)

all_curves = np.array(all_curves)

# --- 3. CALCULATING & SMOOTHING THE 3D SURFACE ---
print("Calculating fluid probability density...")
min_bal = np.min(all_curves)
max_bal = np.max(all_curves)
y_bins = np.linspace(min_bal, max_bal, 120) # Increased resolution
x_trades = np.arange(num_trades)

z_density = np.zeros((len(y_bins)-1, len(x_trades)))

for i in range(num_trades):
    counts, _ = np.histogram(all_curves[:, i], bins=y_bins)
    z_density[:, i] = counts

# Smooth the data to create an organic, continuous wave
z_smoothed = gaussian_filter(z_density, sigma=2.0) 

# --- 4. BUILDING THE AESTHETIC 3D RENDER ---
print("Generating 3D render...")
fig = go.Figure(data=[go.Surface(
    z=z_smoothed, 
    x=x_trades,
    y=y_bins[:-1],
    colorscale='Inferno', # Inferno gives a glowing, fiery depth
    showscale=False, 
    
    # Glossy, sculptural lighting
    lighting=dict(ambient=0.6, diffuse=0.7, specular=0.1, roughness=0.8, fresnel=0.1),
    contours=dict(x=dict(highlight=False), y=dict(highlight=False), z=dict(highlight=False))
)])

# --- 5. INSTAGRAM-READY UI POLISH ---
bg_color = '#050505'
grid_color = 'rgba(255, 255, 255, 0.05)' # Extremely subtle grid

axis_template = dict(
    backgroundcolor="rgba(0,0,0,0)", # Transparent walls
    gridcolor=grid_color,
    showbackground=True,
    zerolinecolor=grid_color,
    color='white', 
    title_font=dict(size=14, color='rgba(255,255,255,0.7)')
)

fig.update_layout(
    title=dict(
        text=f'<b>VARIABLE PROBABILITY SURFACE</b><br>Win Rate: {win_rate*100}% | Avg Win: ${avg_win} | Avg Loss: -${avg_loss}',
        font=dict(size=20, color='#00ff41'),
        x=0.5, 
        y=0.92
    ),
    paper_bgcolor=bg_color, 
    plot_bgcolor=bg_color,
    margin=dict(l=0, r=0, b=0, t=80), 
    
    scene=dict(
        xaxis=dict(title='Trade Number', **axis_template),
        yaxis=dict(title='Account Balance ($)', **axis_template),
        zaxis=dict(title='', showticklabels=False, **axis_template), 
        
        # Perfect camera angle for recording
        camera=dict(eye=dict(x=1.7, y=-1.7, z=0.9)) 
    )
)

filename = "variable_3d_monte_carlo.html"
fig.write_html(filename)
print(f"Done! Open '{filename}' in your web browser.")
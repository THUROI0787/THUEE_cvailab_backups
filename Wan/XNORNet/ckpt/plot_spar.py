import matplotlib.pyplot as plt
import numpy as np

# --- Data extracted from your output ---
# Layer identifiers used for labels
layer_names = [
    'Layer 3', 'Layer 4', 'Layer 6', 'Layer 7', 
    'Layer 8', 'Layer 10', 'Layer 11', 'Layer 12'
]

# Sparsity values (as percentages of +1's)
sparsity_percentages = [
    51.43, 50.69, 49.92, 49.40, 
    50.52, 49.94, 51.00, 47.08
]
# --- End of data ---


# Create the figure and axes for the plot
# The figsize parameter can adjust the overall size of the chart
fig, ax = plt.subplots(figsize=(12, 8))

# Plot the horizontal bar chart
# The y-axis represents the layer names, and the x-axis represents the sparsity
bars = ax.barh(layer_names, sparsity_percentages, color='skyblue')

# --- Chart enhancements ---

# Set the chart title and axis labels
ax.set_title("Sparsity of Binarized Layers (% of +1 Weights)", fontsize=16, pad=20)
ax.set_xlabel('Sparsity (%)', fontsize=12)
ax.set_ylabel('Network Layer (from xnor_01)', fontsize=12)

# Set the X-axis limits to provide a better view of the value differences
# Based on the data, a range between 45% and 55% is appropriate
ax.set_xlim(45, 55)

# Add a vertical reference line at the 50% mark for easy comparison
ax.axvline(x=50, color='crimson', linestyle='--', linewidth=1.5, label='50% Reference Line')
ax.legend()

# Invert the y-axis so that 'Layer 3' appears at the top, matching the list order
ax.invert_yaxis()

# Annotate each bar with its precise value
for bar in bars:
    width = bar.get_width()
    # ax.text() adds text at a specified location on the plot
    # Parameters: x-position, y-position, text to display, vertical alignment, horizontal alignment
    ax.text(width + 0.05,  # x position (slightly to the right of the bar's end)
            bar.get_y() + bar.get_height() / 2, # y position (vertically centered in the bar)
            f'{width:.2f}%', # The text to display, formatted to two decimal places
            va='center',     # Vertically align to the center
            ha='left')       # Horizontally align to the left

# Adjust the plot to ensure everything fits without overlapping
plt.tight_layout()

# Display the final chart
# plt.show()

# If you wish to save the chart to a file, uncomment the line below
plt.savefig('layer_sparsity.png', dpi=300) # dpi sets the resolution of the saved image

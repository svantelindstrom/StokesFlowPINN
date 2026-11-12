import torch
import os 
import matplotlib.pyplot as plt
import numpy as np
from PINN import Net

def velocity_plot_saved_model(file):
    # 1. Arbitrary initialisation (defaults to CPU)
    model = Net(target_mean=[0,0,0], target_std=[1,1,1]) 

    # 2. Load mask and format to [Batch, Channel, Height, Width]
    directory = "./velocity_fields"
    mask_no = 50
    mask_filepath = os.path.join(directory, f"mask_{mask_no:03d}.npz")
    
    true_data = np.load(mask_filepath)
    mask = true_data['mask']
    mask_tensor = torch.tensor(np.transpose(mask), dtype=torch.float32)
    mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)

    # 3. Load checkpoint and force it to CPU
    parameter_filepath = os.path.join('./saved_models/', file)
    checkpoint = torch.load(parameter_filepath, map_location='cpu')

    print(checkpoint['scheduler_state'])

    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    
    with torch.no_grad():
        # Prediction shape: [1, 3, Height, Width]
        prediction = model.unnormalised_prediction(mask_tensor)
        
    # 4. Extract channels and convert back to Numpy
    ux = prediction[0, 0, :, :].numpy()
    uy = prediction[0, 1, :, :].numpy()

    true_u = true_data['velocity']
    true_ux = np.transpose(true_u[0,:,:])
    true_uy = np.transpose(true_u[1,:,:])
    
    # 5. Calculate velocity magnitudes
    pred_velocity_magnitude = np.sqrt(ux**2 + uy**2)
    true_velocity_magnitude = np.sqrt(true_ux**2 + true_uy**2)
    
    # 6. Plotting side-by-side subplots
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: Prediction
    im1 = axes[0].imshow(pred_velocity_magnitude, cmap='viridis', origin='lower')
    axes[0].set_title(f'Predicted Velocity (Mask {mask_no:03d})')
    axes[0].set_xlabel('X')
    axes[0].set_ylabel('Y')
    fig.colorbar(im1, ax=axes[0], label='Velocity Magnitude')
    
    # Plot 2: Ground Truth
    im2 = axes[1].imshow(true_velocity_magnitude, cmap='viridis', origin='lower')
    axes[1].set_title(f'True Velocity (Mask {mask_no:03d})')
    axes[1].set_xlabel('X')
    axes[1].set_ylabel('Y')
    fig.colorbar(im2, ax=axes[1], label='Velocity Magnitude')
    
    plt.tight_layout()
    plt.show()

# Call the function
velocity_plot_saved_model('checkpoint_epoch_199.pth')
import torch
from torch.utils.data import random_split, DataLoader
import torch.optim as optim 
from PINN import Net
from loss import stokes_loss,boundary_loss,PseudoHuber,AdaptiveLoss
from dataset import FluidDataset
from utils import get_dataset_stats
import glob

#Initialising correct device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

#Dataset definition
all_files = glob.glob('./velocity_fields/*.npz')
main_dataset = FluidDataset(all_files)

#Split sizes
train_size = 80
validation_size = 10
test_size = 10 

seed_generator = torch.Generator().manual_seed(123)

train_dataset, validation_dataset, test_dataset = random_split(
    main_dataset, [train_size,validation_size,test_size], generator=seed_generator
)

train_loader = DataLoader(train_dataset,batch_size=4,shuffle=True)
validation_loader = DataLoader(validation_dataset,batch_size=4,shuffle=False)
test_loader = DataLoader(test_dataset,batch_size=4,shuffle=False)

target_mean,target_std = get_dataset_stats(train_loader)

model = Net(target_mean=target_mean,target_std=target_std).to(device)

#Initialising adam optimiser
Adam_optimizer = optim.Adam(model.parameters(), lr = 1e-3)

#Initialising a scheduler for the adam optimiser
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    Adam_optimizer, 
    mode='min', 
    factor=0.5, 
    patience=5, 
    min_lr=1e-6
)

#Training loop

epochs = 200
best_val_loss = float('inf')
checkpoint_save_path = 'drive/MyDrive/PINN_Project/best_unet_model.pth'
loss_balancer = AdaptiveLoss(alpha=0.1)

for epoch in range(epochs):
    train_epoch_loss = 0.0
    for mask, true_ux,true_uy, true_p in train_loader:

        mask = mask.to(device,non_blocking = True)
        true_ux = true_ux.to(device,non_blocking = True)
        true_uy = true_uy.to(device,non_blocking = True)
        true_p = true_p.to(device,non_blocking = True)

        Adam_optimizer.zero_grad()

        prediction = model.unnormalised_prediction(mask)

        pde_loss = stokes_loss(prediction, mask)
        bc_loss = boundary_loss(prediction, mask)
        data_loss = PseudoHuber(prediction, true_ux, true_uy, true_p)

        last_layer = model.out_conv.weight
        loss = loss_balancer(pde_loss, bc_loss, data_loss, last_layer=last_layer)

        train_epoch_loss += loss.item()
        loss.backward()
        Adam_optimizer.step()

    avg_train_loss = train_epoch_loss/len(train_loader)

    model.eval()
    val_epoch_loss = 0.0

    with torch.no_grad():
        for val_mask,val_ux,val_uy,val_p in validation_loader:

            val_mask = val_mask.to(device, non_blocking=True)
            val_ux = val_ux.to(device, non_blocking=True)
            val_uy = val_uy.to(device, non_blocking=True)
            val_p = val_p.to(device, non_blocking=True)

            val_prediction = model.unnormalised_prediction(val_mask)

            val_pde_loss = stokes_loss(val_prediction, val_mask)
            val_bc_loss = boundary_loss(val_prediction, val_mask)
            val_data_loss = PseudoHuber(val_prediction,val_ux,val_uy,val_p)

            val_loss = loss_balancer(val_pde_loss,val_bc_loss,val_data_loss)
            val_epoch_loss += val_loss.item()
    avg_val_loss = val_epoch_loss/len(validation_loader)

    model.train()

    scheduler.step(avg_val_loss)

    if (epoch+1)%10 == 0:
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.5f} | Validation Loss: {avg_val_loss:.5f}")
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        checkpoint = {
            'epoch':epoch,
            'model_state':model.state_dict(),
            'optimizer_state':Adam_optimizer.state_dict(),
            'scheduler_state':scheduler.state_dict(),
            'best_val_loss': best_val_loss,
        }
        torch.save(checkpoint, checkpoint_save_path)
    if (epoch+1)%100 == 0:
        periodic_checkpoint = {
            'epoch':epoch,
            'model_state':model.state_dict(),
            'optimizer_state':Adam_optimizer.state_dict(),
            'scheduler_state':scheduler.state_dict(),
            'avg_val_loss': avg_val_loss,
        }
        periodic_savepath = f'drive/MyDrive/PINN_Project/checkpoint_epoch_{epoch}.pth'
        torch.save(periodic_checkpoint,periodic_savepath)



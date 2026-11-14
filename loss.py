import torch
import torch.nn.functional as F

def stokes_loss(prediction,mask,mu = 1.0,epsilon = 1e-8):
    ux = prediction[:,0:1,:,:]
    uy = prediction[:,1:2,:,:]
    p = prediction[:,2:3,:,:]

    device = prediction.device

    diff_x_kernel = torch.tensor([[0.0,0.0,0.0],[-0.5,0.0,0.5],[0.0,0.0,0.0]],device=device).view(1,1,3,3)
    diff_y_kernel = torch.tensor([[0.0,-0.5,0.0],[0.0,0.0,0.0],[0.0,0.5,0.0]],device=device).view(1,1,3,3)

    laplacian_kernel = torch.tensor([[0.0,1.0,0.0],[1.0,-4.0,1.0],[0.0,1.0,0.0]],device=device).view(1,1,3,3)


    #First derivatives 
    dux_dx = F.conv2d(ux,diff_x_kernel,padding=1)
    duy_dy = F.conv2d(uy,diff_y_kernel,padding=1)

    dp_dx = F.conv2d(p,diff_x_kernel,padding=1)
    dp_dy = F.conv2d(p,diff_y_kernel,padding=1)

    #Second derivatives
    laplace_ux = F.conv2d(ux,laplacian_kernel,padding=1)
    laplace_uy = F.conv2d(uy,laplacian_kernel,padding=1)

    #We expect both mass and momentum to be adhered to so:

    #Mass conservation:
    mass_residual = dux_dx + duy_dy

    #Momentum conservation:
    momentum_residual_x = mu*laplace_ux - dp_dx
    momentum_residual_y = mu*laplace_uy - dp_dy

    fluid_pixels = mask.sum()

    loss_mass = torch.abs(mass_residual*mask).sum()/(fluid_pixels+epsilon)
    loss_momentum_x = torch.abs(momentum_residual_x*mask).sum()/(fluid_pixels+epsilon)
    loss_momentum_y = torch.abs(momentum_residual_y*mask).sum()/(fluid_pixels+epsilon)

    stokes_loss = loss_mass + loss_momentum_x + loss_momentum_y
    
    return stokes_loss 

def boundary_loss(prediction,mask,epsilon=1e-8):        
    ux = prediction[:,0:1,:,:]
    uy = prediction[:,1:2,:,:]

    obstacle = (mask == 0).float()
    obstacle_pixels = obstacle.sum()

    #Masks transposed from LBM to adhere to [batch,channel,height,width]
    top_loss_x = torch.abs(ux[:,:,-1,:]).mean()
    top_loss_y = torch.abs(uy[:,:,-1,:]).mean()

    bottom_loss_x = torch.abs(ux[:,:,0,:]).mean()
    bottom_loss_y = torch.abs(uy[:,:,0,:]).mean()

    obstacle_loss_x = torch.abs(ux*obstacle).sum() / (obstacle_pixels+epsilon)
    obstacle_loss_y = torch.abs(uy*obstacle).sum() / (obstacle_pixels+epsilon)

    return top_loss_x + top_loss_y + bottom_loss_x + bottom_loss_y + obstacle_loss_x + obstacle_loss_y

def PseudoHuber(prediction,true_ux,true_uy,true_p,delta=1e-4):
    ux = prediction[:,0:1,:,:]
    uy = prediction[:,1:2,:,:]
    p = prediction[:,2:3,:,:]

    #Assumes use of Dataloader + 3 dim tensor
    ux_err = true_ux - ux
    uy_err = true_uy - uy
    p_err = true_p - p

    with torch.no_grad():
        current_mae = (torch.abs(ux_err).mean() + torch.abs(uy_err).mean() + torch.abs(p_err).mean()).item()
        delta = max(min(1e-4, current_mae * 0.1),1e-8)

    def PseudoH(a): 
        return (delta**2*(torch.sqrt(1+(a / delta)**2)-1)).mean()
    
    return PseudoH(ux_err) + PseudoH(uy_err) + PseudoH(p_err)

class AdaptiveLoss:
    def __init__(self, alpha=0.1):
        self.alpha = alpha
        self.pde_weight = 1.0
        self.bc_weight = 1.0
        self.data_weight = 1.0

    def __call__(self, pde_loss, bc_loss, data_loss, last_layer=None):

        # For Validation
        if last_layer is None or not torch.is_grad_enabled():
            return (self.pde_weight * pde_loss) + (self.bc_weight * bc_loss) + (self.data_weight * data_loss)

        # For Training
        # Computing gradients
        pde_grad = torch.autograd.grad(pde_loss, last_layer, retain_graph=True)[0]
        bc_grad = torch.autograd.grad(bc_loss, last_layer, retain_graph=True)[0]
        data_grad = torch.autograd.grad(data_loss, last_layer, retain_graph=True)[0]

        # Find target weights and update weights using exponential moving average
        with torch.no_grad():
            max_pde_grad = torch.max(torch.abs(pde_grad))
            mean_bc_grad = torch.mean(torch.abs(bc_grad))
            mean_data_grad = torch.mean(torch.abs(data_grad))
            
            target_bc_weight = max_pde_grad / (mean_bc_grad + 1e-8)
            target_data_weight = max_pde_grad / (mean_data_grad + 1e-8)

            self.bc_weight = (1 - self.alpha) * self.bc_weight + self.alpha * target_bc_weight.item()
            self.data_weight = (1 - self.alpha) * self.data_weight + self.alpha * target_data_weight.item()

        # 3. Return total loss
        return (self.pde_weight * pde_loss) + (self.bc_weight * bc_loss) + (self.data_weight * data_loss)
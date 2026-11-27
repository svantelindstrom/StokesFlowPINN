import os 
import numpy as np
from tqdm import tqdm

def LBM_stokes_solver(mask_filepath: str,max_iters: int = 4000,output_dir: str = "./velocity_fields", save: bool = False) -> tuple[np.ndarray,np.ndarray,np.ndarray]:
    #Loading mask
    mask = np.load(mask_filepath)
    nx, ny = mask.shape

    #Defining obstacles and channel edges
    mask[:,0] = 0
    mask[:,-1] = 0
    obstacle = (mask == 0)

    #Relaxation time (kinematic velocity):
    tau = 1.0
    omega = 1.0 / tau

    #Defining velocities directions:
    e = np.array([[0,0],[1,0],[1,1],[0,1],[-1,1],[-1,0],[-1,-1],[0,-1],[1,-1]])
    #Defining opposite directions
    opposite = [0, 5, 6, 7, 8, 1, 2, 3, 4]
    #Weights for velocity directions:
    w = np.array([4/9,1/9,1/36,1/9,1/36,1/9,1/36,1/9,1/36])

    #Defining Broadcastable w and x,y components of e
    e_x = e[:,0,np.newaxis,np.newaxis]
    e_y = e[:,1,np.newaxis,np.newaxis]
    w_broadcast = w[:,np.newaxis,np.newaxis]

    #Defining density lattice
    rho = np.ones((nx,ny))
    u = np.zeros((2,nx,ny))

    #Defining inlet profile 
    u_max = 0.02
    y_coords = np.arange(ny)
    inlet_profile = 4.0*u_max*y_coords*(ny-1-y_coords)/(ny-1)**2

    #Particle distribution function
    f = np.zeros((9,nx,ny))
    for i in range(9):
        f[i] = rho*w[i]

    for _ in range(max_iters):
        #Calculate macroscopic fluid properties from particle distribution function
        rho = np.sum(f,axis=0)
        u[0] = np.sum(f*e[:,0,np.newaxis,np.newaxis],axis = 0) / rho 
        u[1] = np.sum(f*e[:,1,np.newaxis,np.newaxis],axis = 0) / rho

        #Set velocities inside obtacles to 0 
        u[0,obstacle] = 0
        u[1,obstacle] = 0

        u_sq = u[0]**2 + u[1]**2

        cu = 3.0*(e_x*u[0]+e_y*u[1])

        f_eq = rho*w_broadcast*(1.0+cu+0.5*cu**2-1.5*u_sq)

        f_post = f - omega*(f-f_eq)

        for i in range(9):
            f_post[i,obstacle] = f[opposite[i],obstacle]

        for i in range(9):
            f[i] = np.roll(f_post[i], shift=(e[i, 0], e[i, 1]), axis=(0, 1))

        f[:,-1,:] = f[:,-2,:]

        u[0, 0, :] = inlet_profile
        u[1, 0, :] = 0.0
        rho[0, :] = 1.0 
        u_sq_in = u[0, 0, :]**2 + u[1, 0, :]**2

        for i in range(9):
            cu_in = 3.0 * (e[i, 0] * u[0, 0, :] + e[i, 1] * u[1, 0, :])
            f[i, 0, :] = rho[0, :] * w[i] * (1.0 + cu_in + 0.5 * cu_in**2 - 1.5 * u_sq_in)

    pressure = (1/3)*rho

    velocity_tensor = u.astype(np.float32)
    pressure_tensor = pressure.astype(np.float32)
    mask_tensor = mask.astype(np.bool_)

    if save:
        os.makedirs(output_dir,exist_ok=True)
        filename = os.path.basename(mask_filepath).replace(".npy",".npz")
        save_path = os.path.join(output_dir, filename)

        np.savez_compressed(save_path, mask = mask_tensor,velocity = velocity_tensor,pressure = pressure_tensor)
        tqdm.write(f"Solved LBM to steady state and saved bundle: {save_path}")
    return mask_tensor, velocity_tensor,pressure_tensor


def generate_velocity_profiles(directory = "./masks"):
    mask_files = [f for f in os.listdir(directory) if f.endswith(".npy")]
    
    for filename in tqdm(mask_files, desc="Generating Velocity Fields"):
        filepath = os.path.join(directory, filename)
        LBM_stokes_solver(filepath,save=True)


        
        

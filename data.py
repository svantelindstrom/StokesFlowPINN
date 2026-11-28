import os
import random
import numpy as np
from scipy.ndimage import label
from LBM_solver import generate_velocity_profiles


class Scene:
    """2D binary fluid domain where 1 represents fluid and 0 represents solid obstacles."""
    def __init__(self, width:int, height:int)->None:
        self.width = width
        self.height = height
        # 1 is fluid and 0 is solid mass
        self.grid = np.ones((self.width, self.height), dtype=int)

class Shape:
    """Base class for 2D obstacle geometries stamped onto a Scene."""
    def __init__(self, size: int | tuple[int,int]) -> None:
        self.size = size
        self.obstacle = None

    def draw(self, scene:Scene, coords:tuple[int,int]) -> None:
        """Stamp the local obstacle mask (1s) onto the scene grid as solid walls (0s).

        Args:
            scene: Target Scene instance to modify in place.
            coords: Top-left (x, y) placement coordinates in the scene grid.
        """
        x, y = coords
        w, h = self.obstacle.shape
        
        # Calculate boundaries to prevent out-of-bounds indexing
        end_x = min(x + w, scene.width)
        end_y = min(y + h, scene.height)
        
        obs_w = end_x - x
        obs_h = end_y - y
        
        # Map local obstacle (1s) to the scene as walls (0s)
        scene.grid[x:end_x, y:end_y][self.obstacle[:obs_w, :obs_h] == 1] = 0

class Rectangle(Shape):
    """Solid rectangular obstacle."""
    def __init__(self, size: tuple[int,int]) -> None:
        super().__init__(size)
        self.width = self.size[0]
        self.height = self.size[1]
        # Solid block of 1s representing the local physical obstacle
        self.obstacle = np.ones((self.width, self.height), dtype=int) 

class Circle(Shape):
    """Solid circular obstacle defined within a (2*radius, 2*radius) bounding box."""
    def __init__(self, radius:int) -> None:
        super().__init__(radius)
        self.radius = radius
        
        # Create a bounding box grid
        y, x = np.ogrid[-self.radius:self.radius, -self.radius:self.radius]
        
        # Apply circle equation to generate a boolean mask, convert to integers
        mask = x**2 + y**2 <= self.radius**2
        self.obstacle = mask.astype(int)

class StaggeredPillars(Shape):
    """Rectangular array of circular pillars with alternating column offsets."""
    def __init__(self, size:tuple[int,int], pillar_radius:int, spacing:int) -> None:
        """Initialize the staggered pillar array.

        Args:
            size: Overall (width, height) bounding box of the pillar array.
            pillar_radius: Radius of each individual circular pillar in grid cells.
            spacing: Center-to-center distance between adjacent pillars.
        """
        super().__init__(size)
        self.width = self.size[0]
        self.height = self.size[1]
        self.obstacle = np.zeros((self.width, self.height), dtype=int)
        
        # Pre-generate a single pillar to stamp repeatedly
        pillar = Circle(pillar_radius).obstacle
        pw, ph = pillar.shape
        
        # Stamp pillars across the grid with alternating offsets
        for col_idx, x in enumerate(range(0, self.width - pw, spacing)):
            # Shift every odd column downward by half the spacing distance
            y_offset = 0 if col_idx % 2 == 0 else (spacing // 2)
            
            for y in range(y_offset, self.height - ph, spacing):
                self.obstacle[x:x+pw, y:y+ph] = pillar

def generate_mask_dataset(num_samples:int=100, scene_width:int=256, scene_height:int=128,save_dir:str="./masks") -> None:
    """Generate and save random 2D obstacle masks (.npy) for LBM simulation.

    Each mask randomly selects one of three layouts: a single rectangular block,
    2-4 scattered circles, or a staggered pillar array.

    Args:
        num_samples: Number of binary mask files to generate.
        scene_width: Domain width (x-dimension) in grid cells.
        scene_height: Domain height (y-dimension) in grid cells.
        save_dir: Output directory for saved `.npy` mask files.
    """
    os.makedirs(save_dir,exist_ok=True)

    for i in range(num_samples):
        scene = Scene(scene_width,scene_height)

        config_type = random.choice(["single_block", "scattered_circles","staggered pillars"])

        if config_type == "single_block":
            w = random.randint(20,60)
            h = random.randint(20,60)
            rect = Rectangle((w,h))

            x = random.randint(10,scene_width//2)
            y = random.randint(10,scene_height-h-10)

            rect.draw(scene,(x,y))

        elif config_type == "scattered_circles":
            for _ in range(random.randint(2,4)):
                r = random.randint(8,20)
                circle = Circle(r)

                x = random.randint(10,scene_width - (r*2)-10)
                y = random.randint(10,scene_height - (r*2)-10)
                circle.draw(scene,(x,y))

        elif config_type == "staggered pillars":
            pillar_r = random.randint(4,8)
            spacing = random.randint(pillar_r*3,pillar_r*5)

            array_w = random.randint(60,100)
            array_h = random.randint(60,scene_height-30)
            pillars = StaggeredPillars((array_w,array_h),pillar_r,spacing)

            x = random.randint(20,scene_width//3)
            y = (scene_height-array_h)//2
            pillars.draw(scene,(x,y))

        filepath = os.path.join(save_dir,f"mask_{i:03d}.npy")
        np.save(filepath,scene.grid)

    print(f"Successfully generated {num_samples} binary masks at {save_dir}")


def validate_mask(mask_array: np.ndarray) -> bool:
    """Verify that a mask contains both solid and fluid cells and has a connected fluid path.

    Args:
        mask_array: 2D binary array of shape (width, height), where 1 = fluid and 0 = solid.

    Returns:
        True if the mask is valid and percolates across the domain, False otherwise.
    """
    if not np.any(mask_array == 0):
            return False

    if not np.any(mask_array == 1):
        return False

    labeled_fluid,num_features = label(mask_array == 1) #Label areas of 1's in mask array (fluid sections)

    left_edge_labels = set(labeled_fluid[:,0])
    right_edge_labels = set(labeled_fluid[:,-1])

    left_edge_labels.discard(0)
    right_edge_labels.discard(0)

    path_exists = len(left_edge_labels.intersection(right_edge_labels)) > 0

    return path_exists

def validate_dataset(directory:str = "./masks")->None:
    """Run `validate_mask` on all `.npy` files in a directory and report results.

    Args:
        directory: Path to the folder containing `.npy` mask files.
    """
    valid_count = 0
    failed_files = []

    for filename in os.listdir(directory):
         if filename.endswith(".npy"):
              filepath = os.path.join(directory,filename)
              mask = np.load(filepath)

              if validate_mask(mask):
                   valid_count +=1
              else:
                   failed_files.append(filename)

    print(f"Valid masks: {valid_count}")
    if failed_files:
         print(f"Invalid masks found: {failed_files}")

if __name__ == "__main__":
    generate_mask_dataset(num_samples=100)
    validate_dataset()
    generate_velocity_profiles()

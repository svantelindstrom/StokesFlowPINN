import numpy as np

class Scene:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        # 1 is fluid and 0 is solid mass
        self.grid = np.ones((self.width, self.height), dtype=int)

class Shape:
    def __init__(self, size):
        self.size = size
        self.obstacle = None

    def draw(self, scene, coords):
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
    def __init__(self, size):
        super().__init__(size)
        self.width = self.size[0]
        self.height = self.size[1]
        # Solid block of 1s representing the local physical obstacle
        self.obstacle = np.ones((self.width, self.height), dtype=int) 

class Circle(Shape):
    def __init__(self, radius):
        super().__init__(radius)
        self.radius = radius
        
        # Create a bounding box grid
        y, x = np.ogrid[-self.radius:self.radius, -self.radius:self.radius]
        
        # Apply circle equation to generate a boolean mask, convert to integers
        mask = x**2 + y**2 <= self.radius**2
        self.obstacle = mask.astype(int)

class StaggeredPillars(Shape):
    def __init__(self, size, pillar_radius, spacing):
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

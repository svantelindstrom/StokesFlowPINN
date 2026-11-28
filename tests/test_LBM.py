import pytest 
import numpy as np

def test_density():
    nx,ny = 5,5
    w = np.array([4/9,1/9,1/36,1/9,1/36,1/9,1/36,1/9,1/36])

    f = w[:,np.newaxis,np.newaxis]*np.ones((nx,ny))

    rho = np.sum(f,axis=0)

    expected_rho = np.ones((nx,ny))

    np.testing.assert_allclose(rho,expected_rho,rtol=1e-7)

def test_velocity():
    nx,ny = 5,5

    f = (1/9)*np.ones((9,nx,ny))

    e = np.array([[0,0],[1,0],[1,1],[0,1],[-1,1],[-1,0],[-1,-1],[0,-1],[1,-1]])

    u = np.zeros((2,nx,ny))
    rho = np.sum(f,axis=0)
    u[0] = np.sum(f*e[:,0,np.newaxis,np.newaxis],axis = 0) / rho 
    u[1] = np.sum(f*e[:,1,np.newaxis,np.newaxis],axis = 0) / rho

    u_expected = np.zeros((2,nx,ny))

    np.testing.assert_allclose(u,u_expected,atol=1e-7)

def test_mass_conservation():
    nx, ny = 5, 5
    tau = 1.0
    omega = 1.0 / tau

    e = np.array([[0,0],[1,0],[1,1],[0,1],[-1,1],[-1,0],[-1,-1],[0,-1],[1,-1]])
    w = np.array([4/9,1/9,1/36,1/9,1/36,1/9,1/36,1/9,1/36])

    np.random.seed(42) 
    f = np.random.rand(9, nx, ny)

    rho = np.sum(f, axis=0)
    
    e_x = e[:, 0, np.newaxis, np.newaxis]
    e_y = e[:, 1, np.newaxis, np.newaxis]
    
    u_x = np.sum(f * e_x, axis=0) / rho 
    u_y = np.sum(f * e_y, axis=0) / rho

    u_sq = u_x**2 + u_y**2
    w_broadcast = w[:, np.newaxis, np.newaxis]
    cu = 3.0 * (e_x * u_x + e_y * u_y)
    f_eq = rho * w_broadcast * (1.0 + cu + 0.5 * cu**2 - 1.5 * u_sq)

    f_post = f - omega * (f - f_eq)

    rho_post = np.sum(f_post, axis=0)
    np.testing.assert_allclose(rho, rho_post, rtol=1e-7)

def test_equilibrium_at_rest():
    nx, ny = 5, 5
    
    # D2Q9 constants
    e = np.array([[0,0],[1,0],[1,1],[0,1],[-1,1],[-1,0],[-1,-1],[0,-1],[1,-1]])
    w = np.array([4/9, 1/9, 1/36, 1/9, 1/36, 1/9, 1/36, 1/9, 1/36])
    
    # 1. Setup a random density field, but zero velocity
    np.random.seed(42)
    rho = np.random.rand(nx, ny)
    u_x = np.zeros((nx, ny))
    u_y = np.zeros((nx, ny))
    
    # 2. Calculate equilibrium (f_eq) exactly as your solver does
    u_sq = u_x**2 + u_y**2
    e_x = e[:, 0, np.newaxis, np.newaxis]
    e_y = e[:, 1, np.newaxis, np.newaxis]
    w_broadcast = w[:, np.newaxis, np.newaxis]
    
    cu = 3.0 * (e_x * u_x + e_y * u_y)
    f_eq = rho * w_broadcast * (1.0 + cu + 0.5 * cu**2 - 1.5 * u_sq)
    
    # 3. Mathematically, if u=0, f_eq must exactly equal rho * w_i
    expected_f_eq = rho * w_broadcast
    
    # 4. Verify 
    np.testing.assert_allclose(f_eq, expected_f_eq, atol=1e-7)

def test_streaming():
    nx, ny = 5, 5
    f = np.zeros((9, nx, ny))
    f_post = np.zeros((9, nx, ny))
    e = np.array([[0,0],[1,0],[1,1],[0,1],[-1,1],[-1,0],[-1,-1],[0,-1],[1,-1]])

    # 1. Setup particles
    # Particle A: moving right (i=1, e=[1, 0])
    f_post[1, 2, 2] = 1 
    # Particle B: moving diagonally up-right (i=2, e=[1, 1])
    f_post[2, 2, 2] = 1 
    
    # 2. Perform streaming
    for i in range(9):
        f[i] = np.roll(f_post[i], shift=(e[i, 0], e[i, 1]), axis=(0, 1))

    # 3. Define expected positions
    f_expected = np.zeros((9, nx, ny))
    
    # Particle A should move +1 in x, +0 in y
    f_expected[1, 3, 2] = 1 
    
    # Particle B should move +1 in x, +1 in y
    f_expected[2, 3, 3] = 1 

    np.testing.assert_allclose(f, f_expected, atol=1e-7)

def test_bounce_back():
    nx, ny = 5, 5
    
    obstacle = np.zeros((nx, ny), dtype=bool)
    obstacle[3, 2] = True
    
    f = np.zeros((9, nx, ny))
    f_post = np.zeros((9, nx, ny))
    opposite = [0, 5, 6, 7, 8, 1, 2, 3, 4]

    f[1, 3, 2] = 5.0 

    for i in range(9):
        f_post[i, obstacle] = f[opposite[i], obstacle]
        
    f_expected = np.zeros((9, nx, ny))
    f_expected[5, 3, 2] = 5.0
    
    np.testing.assert_allclose(f_post[:, 3, 2], f_expected[:, 3, 2], atol=1e-7)

def test_inlet_profile():
    nx, ny = 5, 5
    u = np.zeros((2, nx, ny))
    u_max = 0.02

    y_coords = np.arange(ny)
    inlet_profile = 4.0 * u_max * y_coords * (ny - 1 - y_coords) / (ny - 1)**2
    
    u[0, 0, :] = inlet_profile
    u[1, 0, :] = 0.0 

    assert u[0, 0, 0] == 0.0, "Bottom edge velocity should be zero"
    assert u[0, 0, 4] == 0.0, "Top edge velocity should be zero"

    assert u[0, 0, 2] == u_max, "Center velocity should exactly equal u_max"

    np.testing.assert_allclose(u[1, 0, :], np.zeros(ny), atol=1e-7)
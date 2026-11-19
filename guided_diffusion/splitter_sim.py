import meep as mp
import meep.adjoint as mpa
import autograd.numpy as npa
from autograd import tensor_jacobian_product, grad
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import nlopt

Si3N4 = mp.Medium(index=1.99)
SiO2 = mp.Medium(index=1.44)

def splitter_sim(struct_np, t, exp_name, prop_dir='top', save_inter=False, interval=1, flag_last=False):

	mp.verbosity(0)
	struct_np [struct_np > 1] = 1
	struct_np [struct_np < 0 ] = 0
	struct_np = np.squeeze(struct_np)

	waveguide_width = 1.0
	Nx, Ny = 64, 64
	Sx, Sy = 10, 10
	Dx, Dy = 3, 3
	pml_size = 2.0
	resolution = 21

	dv = mp.MaterialGrid(mp.Vector3(Nx, Ny), Si3N4, SiO2, grid_type="U_MEAN")
	dr = mpa.DesignRegion(dv, volume=mp.Volume(center=mp.Vector3(), size=mp.Vector3(Dx, Dy)))

	w   = 1.0      # waveguide width (um), same as the input
	sep = 1.5   # center-to-center spacing of the two outputs (um)

	geometry = [
	    mp.Block(center=mp.Vector3(x=-Sx/4),          size=mp.Vector3(Sx/2, w), material=Si3N4),  # input (left)
	    mp.Block(center=mp.Vector3(x=Sx/4, y= sep/2), size=mp.Vector3(Sx/2, w), material=Si3N4),  # output 1 (right, upper)
	    mp.Block(center=mp.Vector3(x=Sx/4, y=-sep/2), size=mp.Vector3(Sx/2, w), material=Si3N4),  # output 2 (right, lower)
	    mp.Block(center=dr.center, size=dr.size, material=dv),                                  # design region (last = on top)
	]
	fcen = 1 / 1.55
	sources = [mp.EigenModeSource(mp.GaussianSource(fcen, fwidth=0.2 * fcen),
		                      eig_band=1, eig_kpoint=mp.Vector3(1), direction=mp.NO_DIRECTION,
		                      size=mp.Vector3(0, 2), center=mp.Vector3(-2.7))]

	sim = mp.Simulation(cell_size=mp.Vector3(Sx, Sy), boundary_layers=[mp.PML(2.0)],
		            geometry=geometry, sources=sources, resolution=21)

	#sim.add_flux(fcen, 0, 1, mp.FluxRegion(center=mp.Vector3(-2.5, 0),      size=mp.Vector3(0, 2)))    # input
	#sim.add_flux(fcen, 0, 1, mp.FluxRegion(center=mp.Vector3(2.5,  sep/2), size=mp.Vector3(0, sep)))  # output 1
	#sim.add_flux(fcen, 0, 1, mp.FluxRegion(center=mp.Vector3(2.5, -sep/2), size=mp.Vector3(0, sep)))

	TE_o    = mpa.EigenmodeCoefficient(sim, mp.Volume(center=mp.Vector3(-2.5, 0, 0),     size=mp.Vector3(y=2)),   mode=1)
	TE_out1 = mpa.EigenmodeCoefficient(sim, mp.Volume(center=mp.Vector3( 2.5,  sep/2, 0), size=mp.Vector3(y=sep)), mode=1)
	TE_out2 = mpa.EigenmodeCoefficient(sim, mp.Volume(center=mp.Vector3( 2.5, -sep/2, 0), size=mp.Vector3(y=sep)), mode=1)

	ob_list = [TE_o, TE_out1, TE_out2]

	def J(source, out1, out2):
	    return (npa.abs(out1) ** 2 + npa.abs(out2) ** 2) / npa.abs(source) ** 2

	opt = mpa.OptimizationProblem(
	    simulation=sim,
	    objective_functions=J,
	    objective_arguments=ob_list,
	    design_regions=[dr],
	    fcen=fcen,
	    df=0,
	    nf=1
	)
	
	flattened_array = struct_np.flatten()
	opt.update_design([flattened_array])
	
	fom, g = opt([flattened_array])
	fom = fom[0]
	
	return fom, g
	
if __name__ == '__main__':

	from PIL import Image
	img = Image.open('sigma5_10013.png').convert('L')
	struct_np = np.asarray(img, dtype=float)/255.0
	struct_np = (struct_np > 0.5).astype(float)
	assert struct_np.shape == (64, 64), struct_np.shape
	
	print(splitter_sim(struct_np, 1, 'test'))
              

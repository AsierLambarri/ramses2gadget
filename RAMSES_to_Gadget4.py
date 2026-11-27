import os,sys,inspect,time
import glob
import math,string
from subprocess import call
import copy
import csv
import numpy as np
from astropy import units as u
import yt
from yt import *
from yt.units.yt_array import YTQuantity
from yt.fields.particle_fields import add_nearest_neighbor_field
from yt.data_objects.particle_filters import add_particle_filter
from yt.data_objects.particle_unions import ParticleUnion
from yt.utilities.cosmology import Cosmology
from yt.utilities.physical_constants import mp, kb
from pNbody import *
import yt.utilities.physical_constants as constants
from mpl_toolkits.axes_grid1 import AxesGrid
co = Cosmology(hubble_constant=0.7, omega_matter=0.3,omega_lambda=0.7, omega_curvature=0.0)
import h5py

UnitLength_in_cm = 3.085678e21          # 1 kpc
UnitMass_in_g = 1.989e43                # 1e10 Msun
UnitVelocity_in_cm_per_s = 1.0e5        # km/s

UnitTime_in_s = UnitLength_in_cm / UnitVelocity_in_cm_per_s

path_to_run4      =  "/gpfs/projects/ehpc377/HARKONENS/RUN/AGORACosmoRun/hydro_FB4/"
path_to_run5       = "/gpfs/projects/ehpc377/HARKONENS/RUN/HORIZONAGN/hydro/CDM/halo_72815141/"
path_to_run2       =  "/gpfs/projects/ehpc377/HARKONENS/RUN/AGORACosmoRun/hydro_oldcode/"
path_to_run2lr ="/gpfs/projects/ehpc377/HARKONENS/RUN/AGORACosmoRun/hydro_oldcode/lowres/"
path_to_run3="/gpfs/projects/ehpc377/HARKONENS/RUN/AGORACosmoRun/hydro_FB3/"
path_to_run1="/gpfs/projects/ehpc377/HARKONENS/RUN/AGORACosmoRun/hydro_FB1/"

list_outs=['output_00213']
list_path_to_halos = [path_to_run2lr]

#particle_ID_center_file= ["particleID_centerMovie.dat","DM_particleID_out62.dat","DM_particleID_z2.5.dat"]
particle_ID_center_file=["DM_particleID_z2.5.dat"]
# "centerMovie" is for non-AGORA ICs, "z2.5" is for AGORA ICs low res, "out62" is for AGORA ICs HARKONENS resolution

def find_dm_center(ds, ids_file):

    ad = ds.all_data()
    
    dm_ids = ad[("all", "particle_identity")].astype(np.int64)
    dm_pos = np.column_stack([
        ad[("all", "particle_position_x")],
        ad[("all", "particle_position_y")],
        ad[("all", "particle_position_z")]
    ])

    target_ids = np.loadtxt(ids_file, skiprows=1).astype(np.int64)

    mask = np.isin(dm_ids, target_ids)

    if mask.sum() == 0:
        raise ValueError("No matching IDs found.")

    return dm_pos[mask].mean(axis=0)

def load_dataset(path,outfile):
    pf = yt.load(path+outfile,extra_particle_fields=[('particle_potential', 'd'), ("conformal_birth_time", 'd'), ('particle_iron', 'd'), ("particle_birth_mass", 'd'),("kick", 'd'),("particle_oxygen", 'd') ])
#    print(pf.field_list)
#    print(pf.derived_field_list)
    return pf

Zsun=0.02041
MetallicityStarType_to_use = "particle_metal_Z"
MetallicityType_to_use = "metallicity"
GasMassType_to_use = "cell_mass"
PartType_Gas_to_use = "gas"
PartType_StarBeforeFiltered_to_use = "nbody"
MassType_to_use = "particle_mass"
PartType_Star_to_use='star'
StellarMass_initial='particle_birth_mass'
PartType_Dark_to_use='DM'
FormationTimeType_to_use = "star_age"

for path,out,IDcent in zip(list_path_to_halos,list_outs,particle_ID_center_file):
          pf = load_dataset(path,out)
          gamma=pf.gamma
          cent=find_dm_center(pf,path+IDcent)
#          cent=[0.49204774,0.52217266,0.50457593]
#          print(cent)
          ad=pf.all_data()
          center = cent
#          sp = pf.sphere(center, (100,'kpc'))
#          center = sp.quantities.center_of_mass(use_gas=True,use_particles=False)
#          sp = pf.sphere(center, (50,'kpc'))
#          center = sp.quantities.center_of_mass(use_gas=True,use_particles=True)
#          sp = pf.sphere(center, (20,'kpc'))
#          center = sp.quantities.center_of_mass(use_gas=True,use_particles=True)
          sp = pf.sphere(center, (10,'kpc'))
          center = sp.quantities.center_of_mass(use_gas=False,use_particles=True)
          print(center)
#          sp1=pf.sphere(center, (100,'kpc'))
#          p1=ProjectionPlot(pf, 0, (PartType_Gas_to_use, "density"), center = center, data_source=sp1, width = (1000, 'kpc'), weight_field =('gas', 'density'), fontsize=9)
#          p1.save('projection.png')
          Rvir=200
          spvir = pf.sphere(center, (Rvir*2.,'kpc'))

# STARS

          x=spvir[(PartType_Star_to_use, 'particle_position_z')].in_units('kpc')-YTQuantity(center[2].in_units('kpc'),'kpc')
          y=spvir[(PartType_Star_to_use, 'particle_position_x')].in_units('kpc')-YTQuantity(center[0].in_units('kpc'),'kpc')
          z=spvir[(PartType_Star_to_use, 'particle_position_y')].in_units('kpc')-YTQuantity(center[1].in_units('kpc'),'kpc')

          vx=spvir[(PartType_Star_to_use, 'particle_velocity_z')].in_units('km/s')
          vy=spvir[(PartType_Star_to_use, 'particle_velocity_x')].in_units('km/s')
          vz=spvir[(PartType_Star_to_use, 'particle_velocity_y')].in_units('km/s')

          outfile = "snapshot"+out+"_gadget.hdf5"

          star_pos = np.transpose(np.array([x, y, z]))
          star_vel = np.transpose(np.array([vx, vy, vz]))
          star_mass= np.array(YTArray(spvir[(PartType_Star_to_use, StellarMass_initial)],"code_mass", registry=pf.unit_registry).in_units('Msun')/10**10)
          star_birth                =        np.array(spvir[(PartType_Star_to_use,FormationTimeType_to_use)].in_units('Gyr'))
          star_Z                 =  np.array(np.log10(spvir[(PartType_Star_to_use, MetallicityStarType_to_use)]/Zsun))
          star_id = spvir[(PartType_Star_to_use,'particle_identity')] 

# DM

          x=spvir[(PartType_Dark_to_use, 'particle_position_z')].in_units('kpc')-YTQuantity(center[2].in_units('kpc'),'kpc')
          y=spvir[(PartType_Dark_to_use, 'particle_position_x')].in_units('kpc')-YTQuantity(center[0].in_units('kpc'),'kpc')
          z=spvir[(PartType_Dark_to_use, 'particle_position_y')].in_units('kpc')-YTQuantity(center[1].in_units('kpc'),'kpc')
          vx=spvir[(PartType_Dark_to_use, 'particle_velocity_z')].in_units('km/s')
          vy=spvir[(PartType_Dark_to_use, 'particle_velocity_x')].in_units('km/s')
          vz=spvir[(PartType_Dark_to_use, 'particle_velocity_y')].in_units('km/s')

          dm_pos = np.transpose(np.array([x, y, z]))
          dm_vel = np.transpose(np.array([vx, vy, vz]))
          dm_mass= np.array(YTArray(spvir[(PartType_Dark_to_use, 'particle_mass')],"code_mass", registry=pf.unit_registry).in_units('Msun')/10**10)
          dm_id = spvir[(PartType_Dark_to_use,'particle_identity')]

# Gas
          x=spvir[(PartType_Gas_to_use, 'z')].in_units('kpc')-YTQuantity(center[2].in_units('kpc'),'kpc')
          y=spvir[(PartType_Gas_to_use, 'x')].in_units('kpc')-YTQuantity(center[0].in_units('kpc'),'kpc')
          z=spvir[(PartType_Gas_to_use, 'y')].in_units('kpc')-YTQuantity(center[1].in_units('kpc'),'kpc')
          vx=spvir[(PartType_Gas_to_use, 'velocity_z')].in_units('km/s')
          vy=spvir[(PartType_Gas_to_use, 'velocity_x')].in_units('km/s')
          vz=spvir[(PartType_Gas_to_use, 'velocity_y')].in_units('km/s')
          gas_mass= np.array(YTArray(spvir[(PartType_Gas_to_use, GasMassType_to_use)],"code_mass", registry=pf.unit_registry).in_units('Msun')/10**10)
          gas_pos = np.transpose(np.array([x, y, z]))
          gas_vel = np.transpose(np.array([vx, vy, vz]))
          c_s_kms = spvir[(PartType_Gas_to_use,'sound_speed')].in_units("km/s")
          u_kms2 = c_s_kms**2 / (gamma * (gamma - 1.0))
          gas_u                  = u_kms2         # <<< internal energy [(km/s)^2]
          gas_rho                =   np.array(spvir[(PartType_Gas_to_use, 'density')].in_units('Msun/kpc**3')/10**10)       # <<< density [10^10 Msol /kpc^3]
# Alternative computation of temperature/mu and internal energy (to check consistency)
#          P = spvir[("ramses","Pressure")]
#          rho = spvir[("ramses","Density")]
#          u_energy = P / ((gamma - 1.0) * rho)
#          u_energy = u_energy.to("km**2/s**2")
#          from yt.units import mp, kb
#          T_over_mu = (P/rho) * mp/kb
#          T_over_mu = T_over_mu.to("K")
#          print(u_kms2,u_energy,T_over_mu,spvir[(PartType_Gas_to_use, 'temperature_over_mu')])

          Ngas = len(gas_mass)
          gas_id                =   np.arange(1,Ngas+1,dtype=np.uint64)              # <<< IDs of particles

          Ndm = len(dm_mass)
          Nstar = len(star_mass)
##############################################################################
# HDF5
##############################################################################

          with h5py.File(outfile,"w") as f:

    ##########################################################################
    # Header
    ##########################################################################

            h = f.create_group("Header")

            h.attrs["NumPart_ThisFile"] = np.array(
        [Ngas,Ndm,0,0,Nstar,0],
        dtype=np.uint32)

            h.attrs["NumPart_Total"] = np.array(
        [Ngas,Ndm,0,0,Nstar,0],
        dtype=np.uint32)

            h.attrs["NumPart_Total_HighWord"] = np.zeros(6,dtype=np.uint32)

            h.attrs["MassTable"] = np.zeros(6)
            h.attrs["Time"] = pf.current_time.in_units("code_time").value

            h.attrs["Redshift"] = pf.current_redshift

            h.attrs["BoxSize"] = pf.domain_width[0].to("kpc").value

            h.attrs["NumFilesPerSnapshot"] = 1

            h.attrs["Omega0"] = pf.omega_matter

            h.attrs["OmegaLambda"] = pf.omega_lambda

            h.attrs["HubbleParam"] = pf.hubble_constant

            h.attrs["Flag_Sfr"] = 1
            h.attrs["Flag_Cooling"] = 1
            h.attrs["Flag_StellarAge"] = 1
            h.attrs["Flag_Metals"] = 0
            h.attrs["Flag_Feedback"] = 0
            h.attrs["Flag_DoublePrecision"] = 1

            units = f.create_group("Units")

            units.attrs["UnitLength_in_cm"] = UnitLength_in_cm
            units.attrs["UnitMass_in_g"] = UnitMass_in_g
            units.attrs["UnitVelocity_in_cm_per_s"] = UnitVelocity_in_cm_per_s
            units.attrs["UnitTime_in_s"] = UnitTime_in_s

    ##########################################################################
    # Helper
    ##########################################################################

            def write(group,name,data):

                group.create_dataset(
            name,
            data=np.asarray(data),
            compression="gzip",
            compression_opts=6)
    ##########################################################################
    # Gas
    ##########################################################################

            g = f.create_group("PartType0")

            write(g,"Coordinates",gas_pos)
            write(g,"Velocities",gas_vel)
            write(g,"Masses",gas_mass)
            write(g,"ParticleIDs",gas_id)
            write(g,"InternalEnergy",gas_u)
            write(g, "Density", gas_rho)
    ##########################################################################
    # DM
    ##########################################################################

            g1 = f.create_group("PartType1")

            write(g1,"Coordinates",dm_pos)
            write(g1,"Velocities",dm_vel)
            write(g1,"Masses",dm_mass)
            write(g1,"ParticleIDs",dm_id)
        ##########################################################################
    # Stars
    ##########################################################################

            g2 = f.create_group("PartType4")

            write(g2,"Coordinates",star_pos)
            write(g2,"Velocities",star_vel)
            write(g2,"Masses",star_mass)
            write(g2,"ParticleIDs",star_id)
            write(g2, "StellarFormationTime", star_birth)
            write(g2, "Metallicity", star_Z)
            print("Finished writing",outfile)

#%% Run simulation to take snapshots of the lattice gas model with varying temperature in 2D (U = -1)
import multiprocessing as mp
from lglvt import *


Tmeans = np.array([0.4])  # Mean temperature (Tc = 1/(2*np.log(1+np.sqrt(2))) = 0.567 for Tamp = 0)
Tamps = np.array([0.2]) #Tamps = np.array([0.15, 0.2, 0.25])  # Amplitude of temperature variation
inits = ['random']  #  # Initial state ('random', 'sepx', or 'sepy')
#prtcls_log = np.linspace(np.log10(50*100//2), np.log10(200*400//2), 8) #lattice size based on particle number spaced out in log space 
#Lxs = np.int32(np.round(np.sqrt(10**prtcls_log)))
Lxs = np.array([200])
sizes = np.concatenate((Lxs[np.newaxis,:], 2*Lxs[np.newaxis,:]), axis=0).T #lattice sizes
total_step = [5*10**7]  # Total number of time steps, give a value for each element in Tamps
observation_step = [total_step_i//10**2 for total_step_i in total_step]   # Interval of observation
update_step = 10**3 # Interval of update
seeds = np.array([0])
variation = 'sin' # sinodial temperature profile

extra = ''

NumberOfParticles = None #Number of particles  -  None defaults to half filling

free_virtualcores = 2 #cores multiprocessing won't use

if __name__ == '__main__':

    task_iterable = task_generator(sizes, Tmeans, Tamps, inits, seeds, observation_step, total_step, update_step, variation, NumberOfParticles)
    
    with mp.Pool(mp.cpu_count()-free_virtualcores) as p:
        
        for result in p.imap_unordered(func_para, task_iterable):

            pass

    for Tmean in Tmeans:
         for Tamp_idx, Tamp in enumerate(Tamps):
             for init in inits:
                 for seed in seeds:
                    for [Lx, Ly] in sizes:

    #                     #for N in NumberOfParticles:
                        N = Lx**2
                        make_movie(Lx, Ly, N, Tmean, Tamp, init, total_step[Tamp_idx], observation_step[Tamp_idx], update_step, seed, variation)

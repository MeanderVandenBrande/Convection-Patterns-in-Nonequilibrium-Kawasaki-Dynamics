#%% Functions for simulation of the lattice gas model with varying coupling constant 2D (U = -1)
import numpy as np
from scipy.ndimage import label, sum_labels
import multiprocessing as mp
import os
import matplotlib.pyplot as plt
import imageio
import shutil
from numba import njit

# Unit transformation
def cm2inch(value):
    return value/2.54
def cm2point(value):
    return value/2.54*72

# Set global figure parameters
width = cm2inch(8.6)
subfig_label_size = cm2point(0.3)
font_size = cm2point(0.3)
label_size = cm2point(0.4)
legend_size = cm2point(0.4)
plt.rcParams.update({'font.size': font_size, 'axes.labelsize': label_size, 'legend.fontsize': legend_size, 'font.weight': 'normal', 'font.style': 'normal', 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.minor.width': 0.5, 'ytick.minor.width': 0.5, 'xtick.major.pad': 1, 'ytick.major.pad': 1, 'xtick.minor.pad': 1, 'ytick.minor.pad': 1, 'lines.linewidth': 1, 'lines.markersize': 2, 'errorbar.capsize': 3, 'legend.loc': 'best', 'legend.handlelength': 1.5, 'legend.borderaxespad': 0.0, 'legend.handletextpad': 0.3, 'legend.labelspacing': 0.2, 'legend.frameon': False})


# Initialize the configuration as a random state
def initialize_random(Lx, Ly, N, rng):
    config = np.zeros((Lx, Ly), dtype=int)  # (0:empty, 1:occupied) for each site
    # Randomly place N particles
    config_ = config.reshape(Lx*Ly)
    place = np.arange(Lx*Ly)
    rng.shuffle(place)
    config_[place[:N]] = 1
    return config


# Initialize the configuration as the completely separated state along the x axis
def initialize_sepx(Lx, Ly, N):
    config = np.zeros((Lx, Ly), dtype=int)  # (0:empty, 1:occupied) for each site
    # Place N particles at the left side
    config_ = config.reshape(Lx*Ly)
    config_[:N] = 1
    return config


# Initialize the configuration as the completely separated state along the y axis
def initialize_sepy(Lx, Ly, N):
    config = np.zeros((Lx, Ly), dtype=int)  # (0:empty, 1:occupied) for each site
    # Place N particles at the bottom side
    config_ = config.T.reshape(Lx*Ly)
    config_[:N] = 1
    config = config_.reshape(Ly, Lx).T
    return config

def initialize_ny(Lx, Ly, N, n): #create n bands with total N particles
    config = np.zeros((Lx, Ly), dtype=int)  # (0:empty, 1:occupied) for each site
    q, r = np.divmod(Lx*Ly, 2*n)
    idx = np.arange(2*n)*q
    for i in range(r):
        idx[i+1] += 1
    config_ = config.T.reshape(Lx*Ly)
    for i in range(n):
        config_[idx[2*i]:idx[2*i+1]] = 1
    config = config_.reshape(Ly, Lx).T
    return config

# Convert the configuration to the places of particles
def config2places(config):
    places = np.array(np.where(config == 1)).T
    return places


# Get the time step
def get_dt():
    return 1/8

def sawtooth(x):
    x_mod = np.mod(x, 2*np.pi)
    if x_mod > 3*np.pi/2:
        return 2/np.pi*x_mod - 4
    elif x_mod > np.pi/2:
        return -2/np.pi*x_mod + 2
    else:
        return 2/np.pi*x_mod

# Get the varying temperature with sine wave
def get_varTs(Lx, Ly, Tmean, Tamp, variation):    
    def get_varT(x, y):
        if variation == 'sin':
            varT = Tmean+Tamp*np.sin(2*np.pi*x/Lx)
        if variation ==  'saw':
            varT = Tmean+Tamp*sawtooth(2*np.pi*x/Lx)
        return varT

    varT_right = np.zeros((Lx, Ly))  # Temperature for each bond (when hopping right)
    varT_left = np.zeros((Lx, Ly))  # Temperature for each bond (when hopping left)
    varT_up = np.zeros((Lx, Ly))  # Temperature for each bond (when hopping up)
    varT_down = np.zeros((Lx, Ly))  # Temperature for each bond (when hopping down)
    for i in range(Lx):
        for j in range(Ly):
            varT_right[i, j] = get_varT((i+1/2)%Lx, j)
            varT_left[i, j] = get_varT((i-1/2)%Lx, j)
            varT_up[i, j] = get_varT(i, (j+1/2)%Ly)
            varT_down[i, j] = get_varT(i, (j-1/2)%Ly)
    return varT_right, varT_left, varT_up, varT_down

def Glauber(dt,x):
    return 2*dt / (1+np.exp(-x))

def transition_rates(J, dt, varTs, Lx, Ly):
    # returns possible energies of a 6 spin configuration as described above 
    #   a list of size 2^6 of energies indexed by a 6-bit.
    #        5    
    #      4 b 3
    #      1 a 0
    #        2
    # Mapping 64 integers to 6-bit numbers and then to the corresponding configuration.
    all_spins = [np.flip(list(map(int,np.binary_repr(i)))) for i in range(2**6)]
    all_spins = np.int8(2*np.array([np.concatenate((b, np.zeros(6-len(b)))) for b in all_spins])-1)

    varT_right, varT_left, varT_up, varT_down = varTs
    # Hopping probabilities (shape=(Lx, Ly, 2^6))
    thres_right = np.zeros((Lx,Ly,2**6))
    thres_left = np.zeros((Lx,Ly,2**6))
    thres_up = np.zeros((Lx,Ly,2**6))
    thres_down = np.zeros((Lx,Ly,2**6))
    for i in range(Lx):
        for j in range(Ly):

            k = (j+1)%Ly
            E = J*np.sum(all_spins[:,:3]/np.array([[varT_right[i, j], varT_left[i, j], varT_down[i, j]]]), axis=1)
            - J*np.sum(all_spins[:,3:]/np.array([[varT_right[i, k], varT_left[i, k], varT_up[i, k]]]), axis=1) 
            E_hop = J*np.sum(all_spins[:,3:]/np.array([[varT_right[i, k], varT_left[i, k], varT_up[i, k]]]), axis=1)
            - J*np.sum(all_spins[:,:3]/np.array([[varT_right[i, j], varT_left[i, j], varT_down[i, j]]]), axis=1)
            thres_up[i, j] = Glauber(dt, 2*(E_hop-E))

            k = (j-1)%Ly
            E = J*np.sum(all_spins[:,:3]/np.array([[varT_left[i, j], varT_right[i, j], varT_up[i, j]]]), axis=1)
            - J*np.sum(all_spins[:,3:]/np.array([[varT_left[i, k], varT_right[i, k], varT_down[i, k]]]), axis=1) 
            E_hop = J*np.sum(all_spins[:,3:]/np.array([[varT_left[i, k], varT_right[i, k], varT_down[i, k]]]), axis=1)
            - J*np.sum(all_spins[:,:3]/np.array([[varT_left[i, j], varT_right[i, j], varT_up[i, j]]]), axis=1)
            thres_down[i, j] = Glauber(dt, 2*(E_hop-E))

            k = (i+1)%Lx
            E = J*np.sum(all_spins[:,:3]/np.array([[varT_down[i, j], varT_up[i, j], varT_left[i, j]]]), axis=1)
            - J*np.sum(all_spins[:,3:]/np.array([[varT_down[k, j], varT_up[k, j], varT_right[k, j]]]), axis=1) 
            E_hop = J*np.sum(all_spins[:,3:]/np.array([[varT_down[k, j], varT_up[k, j], varT_right[k, j]]]), axis=1)
            - J*np.sum(all_spins[:,:3]/np.array([[varT_down[i, j], varT_up[i, j], varT_left[i, j]]]), axis=1)
            thres_right[i, j] = Glauber(dt, 2*(E_hop-E))

            k = (i-1)%Lx
            E = J*np.sum(all_spins[:,:3]/np.array([[varT_up[i, j], varT_down[i, j], varT_right[i, j]]]), axis=1)
            - J*np.sum(all_spins[:,3:]/np.array([[varT_up[k, j], varT_down[k, j], varT_left[k, j]]]), axis=1) 
            E_hop = J*np.sum(all_spins[:,3:]/np.array([[varT_up[k, j], varT_down[k, j], varT_left[k, j]]]), axis=1)
            - J*np.sum(all_spins[:,:3]/np.array([[varT_up[i, j], varT_down[i, j], varT_right[i, j]]]), axis=1)
            thres_left[i, j] = Glauber(dt, 2*(E_hop-E))

    return thres_right, thres_left, thres_up, thres_down

#Update the configuration
@njit
def update(config, places, varthresh, step, rng, activity, edge_current):
    Lx, Ly = config.shape
    N = len(places)
    thres_right, thres_left, thres_up, thres_down = varthresh

    # Pick random numbers
    idxs = rng.integers(0, N, size=N*step)
    vars = rng.random(N*step)

    #   a list of size 2^6 of energies indexed by a 6-bit.
    #         32    
    #      16 b  8
    #      2  a  1
    #         4
    #   hop from a to b
    
    for idx, var in zip(idxs, vars):
        i, j = places[idx]  # The target site
        thres_cum = 0.0  # Cumulative hopping probability

        # Trial hopping right
        snn = config[(i+1)%Lx, j]
        if snn == 0:
            change_nn_binary = 32*config[(i+2)%Lx, j] + 16*config[(i+1)%Lx, (j+1)%Ly] + 8*config[(i+1)%Lx, (j-1)%Ly] + 4*config[(i-1)%Lx, j] + 2*config[i, (j+1)%Ly] + config[i, (j-1)%Ly]   # Configuration of particles mapped to binary number
            
            thres_cum += thres_right[i, j, change_nn_binary]
            if var < thres_cum:
                config[i, j] = 0
                config[(i+1)%Lx, j] = 1
                places[idx] = (i+1)%Lx, j
                activity[i,j,0] += 1
                edge_current[i,j,0] += 1
                continue
        # Trial hopping left
        snn = config[(i-1)%Lx, j]
        if snn == 0:
            change_nn_binary = 32*config[(i-2)%Lx, j] + 8*config[(i-1)%Lx, (j+1)%Ly] + 16*config[(i-1)%Lx, (j-1)%Ly] + 4*config[(i+1)%Lx, j] + config[i, (j+1)%Ly] +2*config[i, (j-1)%Ly]
            thres_cum += thres_left[i, j, change_nn_binary]
            if var < thres_cum:
                config[i, j] = 0
                config[(i-1)%Lx, j] = 1
                places[idx] = (i-1)%Lx, j
                activity[(i-1)%Lx,j,0] += 1
                edge_current[(i-1)%Lx,j,0] += -1
                continue
        # Trial hopping up
        snn = config[i, (j+1)%Ly]
        if snn == 0:
            change_nn_binary = 32*config[i, (j+2)%Ly] + 8*config[(i+1)%Lx, (j+1)%Ly] + 16*config[(i-1)%Lx, (j+1)%Ly] + 4*config[i, (j-1)%Ly] + config[(i+1)%Lx, j] + 2*config[(i-1)%Lx, j]
            thres_cum += thres_up[i, j, change_nn_binary]
            if var < thres_cum:
                config[i, j] = 0
                config[i, (j+1)%Ly] = 1
                places[idx] = i, (j+1)%Ly
                activity[i,j,1] += 1
                edge_current[i,j,1] += 1
                continue
        # Trial hopping down
        snn = config[i, (j-1)%Ly]
        if snn == 0:
            change_nn_binary = 32*config[i, (j-2)%Ly] + 16*config[(i+1)%Lx, (j-1)%Ly] + 8*config[(i-1)%Lx, (j-1)%Ly] + 4*config[i, (j+1)%Ly] + 2*config[(i+1)%Lx, j] + config[(i-1)%Lx, j]
            thres_cum += thres_down[i, j, change_nn_binary]
            if var < thres_cum:
                config[i, j] = 0
                config[i, (j-1)%Ly] = 1
                places[idx] = i, (j-1)%Ly
                activity[i,(j-1)%Ly,1] += 1
                edge_current[i,(j-1)%Ly,1] += -1
                continue

def file_name(init,Lx,Ly,N,Tmean,Tamp,logtotal, logup, seed, variant='sin'):
    return 'snapshots_InhomEq_'+variant+f'_init{init}_Lx{Lx}_Ly{Ly}_N{N}_Tmean{Tmean:.3g}_Tamp{Tamp:.3g}_logtot{logtotal:.3g}_logup{logup:.3g}_seed{seed}'

def find_string_in_dir(directory_name,  file_name1, file_name2): #https://stackoverflow.com/questions/34530237/find-files-in-a-directory-containing-desired-string-in-python
    directory = os.listdir(directory_name) 
    eligible_files = []
    for fname in directory:
        if os.path.isfile(directory_name + os.sep + fname):
            if file_name1 in fname and file_name2 in fname:
                eligible_files.append(fname)
                #print('found string in file %s' % fname)
            #else:
                #print('string not found')
    if len(eligible_files) == 0:
        return False, []
    else:
        return True, eligible_files

def get_stored_logtot(directory_name, file_name1, file_name2, longest_logtot):
    # checks if the file or a file over a longer time span already exists
    any_files, eligible_files = find_string_in_dir(directory_name,  file_name1, file_name2)
    if any_files == False:
        return False, longest_logtot
    greaterorequal_files = False
    for i, fname in enumerate(eligible_files):
        length = float(fname.split("_logtot")[1].split("_logup")[0])
        if longest_logtot <= length:
            greaterorequal_files = True
            longest_logtot = length 
    if greaterorequal_files == False:
        return False, longest_logtot
    else:
        return True, longest_logtot

# Sample and save snapshots using the varying temperature with sawtooth
def sample_snapshots_saw(Lx, Ly, N, Tmean, Tamp, init, total_step, observation_step, update_step, seed):
    return sample_snapshots(Lx, Ly, N, Tmean, Tamp, init, total_step, observation_step, update_step, seed, 'saw')
    
# Sample and save snapshots using the varying temperature with sine wave
def sample_snapshots_sin(Lx, Ly, N, Tmean, Tamp, init, total_step, observation_step, update_step, seed):
    return sample_snapshots(Lx, Ly, N, Tmean, Tamp, init, total_step, observation_step, update_step, seed, 'sin')
    
def sample_snapshots(Lx, Ly, N, Tmean, Tamp, init, total_step, observation_step, update_step, seed, variation):
    directory_name = f'../data/snapshots/'
    file = directory_name + file_name(init,Lx,Ly,N,Tmean,Tamp,np.log10(total_step), np.log10(update_step), seed,variation)+'.npz'
    directory_name_current = f'../data/currents/'
    file_current = directory_name_current + file_name(init,Lx,Ly,N,Tmean,Tamp,np.log10(total_step), np.log10(update_step), seed,variation)+'.npz'
    # If we already have the data, we skip the simulation
    if os.path.isfile(file) and os.path.isfile(file_current):
        print(file, 'already exists')
        return None
    if total_step % observation_step != 0:
        raise ValueError("total_step must be divisible by observation_step")
    if observation_step % update_step != 0:
        raise ValueError("observation_step must be divisible by update_step")
    rng = np.random.default_rng(seed)
    varTs = get_varTs(Lx, Ly, Tmean, Tamp, variation)
    dt = get_dt()
    varthresh =  transition_rates(1, dt, varTs, Lx, Ly)

    if init == 'random':
        config = initialize_random(Lx, Ly, N, rng)
    elif init == 'sepx':
        config = initialize_sepx(Lx, Ly, N)
    elif init == 'sepy':
        config = initialize_sepy(Lx, Ly, N)
    else:
        for n in range(20):
            if init == str(n)+'y':
                config = initialize_ny(Lx, Ly, N, n)
                break
    places = config2places(config) 

    configs = np.zeros((total_step//observation_step+1, Lx, Ly), dtype=int)
    configs[0] = config
    activities = np.zeros((total_step//observation_step+1, Lx, Ly, 2), dtype=np.float32)
    activities[0] = 0
    activity = np.zeros((Lx, Ly, 2), dtype=int)
    edge_currents = np.zeros((total_step//observation_step+1, Lx, Ly, 2), dtype=np.float32)
    edge_currents[0] =  0
    edge_current = np.zeros((Lx, Ly, 2), dtype=int)
    
    for i in range(1, total_step//observation_step+1):
        for _ in range(observation_step//update_step):
            update(config, places, varthresh, update_step, rng, activity, edge_current)
        configs[i] = config
        activities[i] = activity
        activity[:] = 0
        edge_currents[i] = edge_current
        edge_current[:] = 0
        
    if os.path.isdir('../data/snapshots') == False:
        os.makedirs('../data/snapshots', exist_ok=True)
    np.savez_compressed(file, Lx=Lx, Ly=Ly, N=N, Tmean=Tmean, Tamp=Tamp, init=init, total_step=total_step, observation_step=observation_step, update_step=update_step, seed=seed, configs=configs)
    if os.path.isdir('../data/currents') == False:
        os.makedirs('../data/currents', exist_ok=True)
    np.savez_compressed(file_current, Lx=Lx, Ly=Ly, N=N, Tmean=Tmean, Tamp=Tamp, init=init, total_step=total_step, observation_step=observation_step, update_step=update_step, seed=seed, activities=activities, edge_currents=edge_currents)

def func_para(Tmean_Tamp_init_size):
    Tmean, Tamp, init, [Lx, Ly], N, seed, observation_step, total_step, update_step, variation = Tmean_Tamp_init_size
    sample_snapshots(Lx, Ly, N, Tmean, Tamp, init, total_step, observation_step, update_step, seed, variation)

def task_generator(sizes, Tmeans, Tamps, inits, seeds, observation_steps, total_steps, update_step, variation, Ns=None):
    for [Lx, Ly] in sizes:
        if Ns == None:
            Ns_iter = np.array([Lx*Ly//2]) # half filling if not specified
        else:
            Ns_iter = Ns
        for N in Ns_iter:
            for Tmean in Tmeans:
                for Tamp_idx in np.arange(len(Tamps)):
                    for init in inits:
                        for seed in seeds:
                            Tamp = Tamps[Tamp_idx]
                            observation_step = observation_steps[Tamp_idx]
                            total_step =total_steps[Tamp_idx]
                            
                            # Only yield a task if the file doesn't exist.
                            directory_name = f'../data/snapshots/'
                            file = directory_name + file_name(init,Lx,Ly,N,Tmean,Tamp,np.log10(total_step), np.log10(update_step), seed,variation)+'.npz'
                            directory_name_current = f'../data/currents/'
                            file_current = directory_name_current + file_name(init,Lx,Ly,N,Tmean,Tamp,np.log10(total_step), np.log10(update_step), seed,variation)+'.npz'
                            # If we already have the data, we skip the simulation
                            longest_logtot = np.log10(total_step)
                            if os.path.isfile(file) and os.path.isfile(file_current):
                            #any_files, longest_logtot = get_stored_logtot(directory_name, f'snapshots_'+variation+f'_init{init}_Lx{Lx}_Ly{Ly}_N{N}_Tmean{Tmean:.3g}_Tamp{Tamp:.3g}_', f'_logup{np.log10(update_step):.3g}_seed{seed}.', np.round(np.log10(total_step),2))
                            #if any_files == True:
                                print(directory_name + file_name(init,Lx,Ly,N, Tmean,Tamp,longest_logtot, np.log10(update_step),seed,variation)+'.npz', 'already exists')
                                #print(file, 'already exists')
                                continue
                            else:
                                print('simulating ', directory_name + file_name(init,Lx,Ly,N, Tmean,Tamp,longest_logtot, np.log10(update_step),seed,variation)+'.npz')
                                yield (Tmean, Tamp, init, [Lx, Ly], N, seed, observation_step, total_step, update_step, variation)

# Make a movie of snapshots
def make_movie(Lx, Ly, N, Tmean, Tamp, init, total_step, observation_step, update_step, seed, variation='sin',interval=1):
    directory_movie_name = f'../results/snapshots/T_amp={Tamp:.3g}/Lx={Lx}/'
    file_movie = directory_movie_name + file_name(init,Lx,Ly,N, Tmean,Tamp,np.log10(total_step), np.log10(update_step),seed,variation)+'.mp4'
    if os.path.isfile(file_movie):
        print(file_movie, 'already exists')
        return None

    directory_name = f'../data/snapshots/'
    file = directory_name + file_name(init,Lx,Ly,N,Tmean,Tamp, np.log10(total_step), np.log10(update_step), seed, variation)+'.npz'
  
    data = np.load(file)
    configs = data['configs']
    steps = np.arange(0, total_step+1, observation_step)

    # if os.path.isdir('../results') == False:
    #     os.mkdir('../results')
    for i_snap, config in enumerate(configs):
        if i_snap % interval == 0:
            step = i_snap*observation_step
            fig, ax = plt.subplots(figsize=(width, width))
            ax.imshow(config.T, cmap='Greys', origin='lower', vmin=0, vmax=1)
            ax.set_title(f'{step}')
            if os.path.isdir(directory_movie_name+'img') == False:
                os.makedirs(directory_movie_name+'img', exist_ok=True)
            plt.savefig(directory_movie_name+f'img/img_{i_snap}.png', transparent=False, facecolor='white')
            plt.close()
    frames = []
    for i_snap in range(0, len(configs), interval):
        frames.append(imageio.v3.imread(directory_movie_name+f'img/img_{i_snap}.png'))
    imageio.mimsave(file_movie, frames, fps=np.ceil(len(steps)/100))
    shutil.rmtree(directory_movie_name+'img')


# Count the total cluster number (with size >= minsize) on the right side for a given configuration
def count_clusters_right(config, minsize_cluster):
    Lx, Ly = config.shape
    Lx_r = Lx//2
    config_r = config[Lx_r:, :]  # Configuration on the right side

    # Label the clusters (connected components) on the right side considering PBC along the y-axis
    labels, num = label(config_r)
    # Consider the periodic boundary condition and relabel the connected components
    for i in range(Lx_r):
        if labels[i, 0] != 0 and labels[i, -1] != 0 and labels[i, 0] != labels[i, -1]:
            labels[labels == labels[i, -1]] = labels[i, 0]
    # Size of each cluster
    sizes = sum_labels(config_r, labels, index=range(1, num+1))
    # Number of clusters with size >= minsize
    num_clusters = np.sum(sizes >= minsize_cluster)

    return num_clusters
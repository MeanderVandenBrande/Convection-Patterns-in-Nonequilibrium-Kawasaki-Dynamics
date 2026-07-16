 #%% Functions for simulation of the lattice gas model with varying temperature in 2D (U = -1)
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
def initialize_sepx(Lx, Ly, N, version='normal'):
    config = np.zeros((Lx, Ly), dtype=int)  # (0:empty, 1:occupied) for each site
    # Place N particles at the left side
    config_ = config.reshape(Lx*Ly)
    config_[:N] = 1
    if version == 'shifted':
        return np.roll(config, Lx//4, axis=0)
    else:
        return config

# Initialize the configuration as the completely separated state along the y axis
def initialize_sepy(Lx, Ly, N):
    config = np.zeros((Lx, Ly), dtype=int)  # (0:empty, 1:occupied) for each site
    # Place N particles at the bottom side
    config_ = config.T.reshape(Lx*Ly)
    config_[:N] = 1
    config = config_.reshape(Ly, Lx).T
    return config
    

def initialize_ny(Lx, Ly, N, n, version='normal'): #create n bands with total N particles
    config = np.zeros((Lx, Ly), dtype=int)  # (0:empty, 1:occupied) for each site
    q, r = np.divmod(Lx*Ly, 2*n)
    idx = np.arange(2*n)*q
    if version == 'staggered': # makes alternating gaps of double and half width
        for i in range(2*n):
            idx[i] += (-1)**(i//2)*np.round(q/6)
    for i in range(1,r//2+1):
        idx[i] += (-1)**(i-1)*1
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

def RadCos(z, w):
    x = (2*z-1)*0.88383044
    y = (2*w-1)*0.88383044
    r2 = x**2 + y**2
    return np.where(r2 >= 1, 1, np.cos(2 * np.pi * np.sqrt(r2)))

def _RadCos(z, w):
    x = (2*z-1)*0.32445304
    y = (2*w-1)*0.32445304
    r2 = x**2 + y**2
    return np.where(r2 >= 1/4, 1, -np.cos(2 * np.pi * np.sqrt(r2)))

# Get the varying temperature with sine wave
def get_varTs(Lx, Ly, Tmean, Tamp, variation):    
    def get_varT(x, y):
        if variation == 'sin' or variation == 'sinTimeDil':
            varT = Tmean+Tamp*np.sin(2*np.pi*x/Lx)
        if variation ==  'saw':
            varT = Tmean+Tamp*sawtooth(2*np.pi*x/Lx)
        if variation == 'OrthSin':
            varT = Tmean+Tamp*np.sin(2*np.pi*x/Lx)*np.sin(2*np.pi*y/Ly)
        if variation == 'RadCos':
            varT = Tmean+Tamp*RadCos(x/Lx, y/Ly)
        if variation == 'minRadCos':
            varT = Tmean+Tamp*_RadCos(x/Lx, y/Ly)
        if variation == '1overSin':
            varT = 1/(2*np.log(1+np.sqrt(2)))*1/(Tmean-Tamp*np.sin(2*np.pi*x/Lx))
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

@njit
def transition_rates(J, dt, varTs, Lx, Ly):
    varT_right, varT_left, varT_up, varT_down = varTs
    # Define the hopping threshold (shape=(Lx, Ly, 7))
    changes_nn = np.arange(-3, 4)  # Change in the number of neighboring particles
    thres_right = 2*dt / (1+np.exp(-changes_nn/varT_right.reshape(Lx, Ly, 1)))  # Hopping probabilities (shape=(Lx, Ly, 7))
    thres_left = 2*dt / (1+np.exp(-changes_nn/varT_left.reshape(Lx, Ly, 1)))
    thres_up = 2*dt / (1+np.exp(-changes_nn/varT_up.reshape(Lx, Ly, 1)))
    thres_down = 2*dt / (1+np.exp(-changes_nn/varT_down.reshape(Lx, Ly, 1)))
    return thres_right, thres_left, thres_up, thres_down

def spatial_varying_dt(trans_rates, varTs, Lx, Ly):
    new_rates = []
    for i, rate in enumerate(trans_rates):
        varT_norm = (varTs[i]/np.max(varTs[i])).reshape(Lx, Ly, 1)
        new_rates.append(rate*varT_norm)
        
    thres_right, thres_left, thres_up, thres_down = new_rates
    return thres_right, thres_left, thres_up, thres_down

#Update the configuration
@njit
def update(config, places, trans_rates, step, rng, activity, edge_current):
    Lx, Ly = config.shape
    N = len(places)
    middle = Lx//2
    thres_right, thres_left, thres_up, thres_down = trans_rates

    # Pick random numbers
    idxs = rng.integers(0, N, size=N*step)
    vars = rng.random(N*step)

    for idx, var in zip(idxs, vars):
        i, j = places[idx]  # The target site
        thres_cum = 0.0  # Cumulative hopping probability

        # Trial hopping right
        snn = config[(i+1)%Lx, j]
        if snn == 0:
            change_nn = config[(i+2)%Lx, j] + config[(i+1)%Lx, (j+1)%Ly] + config[(i+1)%Lx, (j-1)%Ly] - config[(i-1)%Lx, j] - config[i, (j+1)%Ly] - config[i, (j-1)%Ly] + 3  # Change in the number of neighboring particles (shifted by 3)
            thres_cum += thres_right[i, j, change_nn]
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
            change_nn = config[(i-2)%Lx, j] + config[(i-1)%Lx, (j+1)%Ly] + config[(i-1)%Lx, (j-1)%Ly] - config[(i+1)%Lx, j] - config[i, (j+1)%Ly] - config[i, (j-1)%Ly] + 3
            thres_cum += thres_left[i, j, change_nn]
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
            change_nn = config[i, (j+2)%Ly] + config[(i+1)%Lx, (j+1)%Ly] + config[(i-1)%Lx, (j+1)%Ly] - config[i, (j-1)%Ly] - config[(i+1)%Lx, j] - config[(i-1)%Lx, j] + 3
            thres_cum += thres_up[i, j, change_nn]
            if var < thres_cum:
                config[i, j ] = 0
                config[i, (j+1)%Ly] = 1
                places[idx] = i, (j+1)%Ly
                activity[i,j,1] += 1
                edge_current[i,j,1] += 1
                continue
        # Trial hopping down
        snn = config[i, (j-1)%Ly]
        if snn == 0:
            change_nn = config[i, (j-2)%Ly] + config[(i+1)%Lx, (j-1)%Ly] + config[(i-1)%Lx, (j-1)%Ly] - config[i, (j+1)%Ly] - config[(i+1)%Lx, j] - config[(i-1)%Lx, j] + 3
            thres_cum += thres_down[i, j, change_nn]
            if var < thres_cum:
                config[i, j] = 0
                config[i, (j-1)%Ly] = 1
                places[idx] = i, (j-1)%Ly
                activity[i,(j-1)%Ly,1] += 1
                edge_current[i,(j-1)%Ly,1] += -1
                continue

def file_name(init,Lx,Ly,N,Tmean,Tamp,logtotal, logup, seed, variant='sin'):
    return 'snapshots_'+variant+f'_init{init}_Lx{Lx}_Ly{Ly}_N{N}_Tmean{Tmean:.3g}_Tamp{Tamp:.3g}_logtot{logtotal:.3g}_logup{logup:.3g}_seed{seed}'

def file_name_beta(init,Lx,Ly,N,Tmean,Tamp,logtotal, logup, seed, variant='1overSin'):
    return 'snapshots_'+variant+f'_init{init}_Lx{Lx}_Ly{Ly}_N{N}_bmeanDivbc{Tmean:.3g}_bampDivbc{Tamp:.3g}_logtot{logtotal:.3g}_logup{logup:.3g}_seed{seed}'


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
    longest_logtot = np.log10(total_step)

    if total_step % observation_step != 0:
        raise ValueError("total_step must be divisible by observation_step")
    if observation_step % update_step != 0:
        raise ValueError("observation_step must be divisible by update_step")
    rng = np.random.default_rng(seed)
    varTs = get_varTs(Lx, Ly, Tmean, Tamp, variation)
    dt = get_dt()
    trans_rates = transition_rates(1, dt, varTs, Lx, Ly)
    if variation == 'sinTimeDil':
        trans_rates = spatial_varying_dt(trans_rates, varTs, Lx, Ly)

    if init == 'random':
        config = initialize_random(Lx, Ly, N, rng)
    elif init == 'sepx':
        config = initialize_sepx(Lx, Ly, N)
    elif init == 'sepx_shifted':
        config = initialize_sepx(Lx, Ly, N, 'shifted')
    elif init == 'sepy':
        config = initialize_sepy(Lx, Ly, N)
    else:
        for n in range(30):
            if init == str(n)+'y':
                config = initialize_ny(Lx, Ly, N, n)
                break
            elif init == str(n)+'y'+'_staggered': 
                config = initialize_ny(Lx, Ly, N, n, 'staggered')
                break
    places = config2places(config) 

    configs = np.zeros((total_step//observation_step+1, Lx, Ly), dtype=bool)
    configs[0] = config
    activities = np.zeros((total_step//observation_step+1, Lx, Ly, 2), dtype=int)
    activities[0] = 0
    activity = np.zeros((Lx, Ly, 2), dtype=int)
    edge_currents = np.zeros((total_step//observation_step+1, Lx, Ly, 2), dtype=int)
    edge_currents[0] =  0
    edge_current = np.zeros((Lx, Ly, 2), dtype=int)

    
    for i in range(1, total_step//observation_step+1):
        for _ in range(observation_step//update_step):
            update(config, places, trans_rates, update_step, rng, activity, edge_current)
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
    if variation != '1overSin':
        directory_movie_name = f'../results/snapshots/T_amp={Tamp:.3g}/Lx={Lx}/' 
        file_movie = directory_movie_name + file_name(init,Lx,Ly,N, Tmean,Tamp,np.log10(total_step), np.log10(update_step),seed,variation)+'.mp4'
    else:
        directory_movie_name = f'../results/snapshots/bampDivbc={Tamp:.3g}/Lx={Lx}/' 
        file_movie = directory_movie_name + file_name_beta(init,Lx,Ly,N,Tmean,Tamp, np.log10(total_step), np.log10(update_step), seed, variation)+'.mp4'


    #any_movie_files, longest_movie_logtot = get_stored_logtot(directory_movie_name, f'snapshots_'+variation+f'_init{init}_Lx{Lx}_Ly{Ly}_N{N}_Tmean{Tmean:.3g}_Tamp{Tamp:.3g}_', f'_logup{np.log10(update_step):.3g}_seed{seed}.', np.round(np.log10(total_step),2))

    if os.path.isfile(file_movie):
        print(file_movie, 'already exists')
    #if any_movie_files == True:
        #print(directory_movie_name + file_name(init,Lx,Ly,N,Tmean,Tamp,longest_movie_logtot, np.log10(update_step), seed,variation)+'.gif', 'already exists')
        return None

    directory_name = f'../data/snapshots/'
    file = directory_name + file_name(init,Lx,Ly,N,Tmean,Tamp, np.log10(total_step), np.log10(update_step), seed, variation)+'.npz'
        
    data = np.load(file)
    configs = data["configs"]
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
from astropy.cosmology import FlatLambdaCDM
from astropy.io import fits, ascii
import matplotlib.pyplot as plt 
import numpy as np 
import os
from photutils.aperture import EllipticalAperture
from scipy.signal import fftconvolve
from scipy.optimize import curve_fit
import numpyro
import numpyro.distributions as dist
from numpyro.infer import NUTS, MCMC, init_to_value
import arviz as az
import corner
import sys

import jax
import jax.numpy as jnp
import jax.scipy as jscipy

from star_subtraction import Psf

from lmfit import Parameters
import lmfit 

"""
CUTOUT PREPARATION
"""

gama_table = ascii.read('data/gama_sample.tbl')
camira_table = ascii.read('data/camira_sample.tbl')
psf = Psf()
psf_profile = psf.profile
psf_r = psf.r
psf = jnp.array(psf.psf_template)
cosmo = FlatLambdaCDM(H0=70, Om0=0.3)

def sb2counts(sb):
    return 10**(-0.4*(sb - 2.5*np.log10(63095734448.0194) - 5.*jnp.log10(0.168)))

def counts2sb(count):
    return 2.5 * jnp.log10(63095734448.0194 / count) + 5 * jnp.log10(0.168)

cluster_id = int(sys.argv[1])
print(f'======\n{cluster_id}\n======')

if cluster_id < 130:
    # CAMIRA cluster
    sample = 'camira'
    folder = f'results/camira/{cluster_id}/'
    path = f'{folder}sb_prof.tbl'
    if os.path.exists(path):
        sb_prof = ascii.read(path)
        isophotes_table = ascii.read(folder+'isophotes_table.tbl', format='fixed_width')
        z = camira_table[camira_table['ID'] == cluster_id]['z_cl']
        smas = sb_prof['smas (pix)']
        smas_kpc = (smas * 0.168 / cosmo.arcsec_per_kpc_proper(z)).value
        sb_prof['smas (kpc)'] = smas_kpc
    else:
        print('Cluster ID invalid')
        sys.exit(1)
else:
    # GAMA cluster
    sample = 'gama'
    folder = f'results/gama/{cluster_id}/'
    path = f'{folder}sb_prof.tbl'
    if os.path.exists(path):
        sb_prof = ascii.read(path)
        isophotes_table = ascii.read(folder+'isophotes_table.tbl', format='fixed_width')
        z = gama_table[gama_table['GroupID'] == cluster_id]['IterCenZ']
        smas = sb_prof['smas (pix)']
        smas_kpc = (smas * 0.168 / cosmo.arcsec_per_kpc_proper(z)).value
        sb_prof['smas (kpc)'] = smas_kpc
    else:
        print('Cluster ID invalid')
        sys.exit(1)

sb_lim = sb_prof['sb_lim'][0]
# valid = np.where((sb_prof['sbs'] >= sb_lim))[0]
lim = len(sb_prof['sbs'])

# if len(valid) == 0:
#     lim = len(sb_prof['sbs'])
# else:
#     lim = valid[0]
#     # Now remove any trailing nans as well
#     not_nans_idx = np.where(~np.isnan(sb_prof['sbs'][:lim]))[0]
#     if len(not_nans_idx) > 0:
#         # Find last non-nan value and slice
#         last_valid = not_nans_idx[-1]
#         lim = last_valid + 1
     
not_nans = ~np.isnan(sb_prof['sbs'][:lim])

# To avoid weighting the fit more at small radii, throw out some points keeping
# only those that are >=10px apart
last_diff = sb_prof['smas (pix)'][:lim][-1] - sb_prof['smas (pix)'][:lim][-2]
if last_diff < 10:
    # Use all points
    cut = np.ones_like(sb_prof['sbs'][:lim], dtype=bool)
else:
    cut = np.zeros_like(sb_prof['sbs'][:lim], dtype=bool)
    diff = 10
    prev_pt = 0
    for i,pt in enumerate(sb_prof['smas (pix)'][:lim]):
        diff += pt - prev_pt
        if diff >= 10:
            diff = 0
            cut[i] = True
        prev_pt = pt

image_shape = (int(isophotes_table['sma'][lim-1])*2,int(isophotes_table['sma'][lim-1])*2)

if psf.shape[0] > image_shape[0]:
    # Crop the PSF such that the minimum value < 10^3*surface brightness limit, 
    # or to the size of the image, whichever is smaller
    psf_centre = psf.shape[0]//2, psf.shape[1]//2
    image_halfsize = image_shape[0]//2

    max_img = sb2counts(np.min(sb_prof['sbs']))
    where = np.where(psf_profile*max_img < (sb2counts(sb_lim) / 1e3))[0]
    if len(where) > 0:
        r_max = psf_r[where[0]]
        r_max = int(np.ceil(np.min([r_max, image_halfsize])))
    else:
        r_max = image_halfsize

    psf = psf[psf_centre[0]-r_max:psf_centre[0]+r_max+1, psf_centre[1]-r_max:psf_centre[1]+r_max+1]
psf_size = psf.shape[0]

"""
PRECOMPUTION OF ELLIPTICAL MODELS AND APERTURES
"""

# Create the elliptical model that will be used for PSF convolution stuff
# Using the known isophotes, create the labelled ellipse model for easy updating
# with new Sersic parameters

# Create the elliptical model that will be used for PSF convolution stuff
# Using the known isophotes, create the labelled ellipse model for easy updating
# with new Sersic parameters
image_shape = (image_shape[0]+psf_size//2, image_shape[1]+psf_size//2)
lookup_image = np.zeros((image_shape[0], image_shape[1]), dtype=int)
centre = image_shape[0]/2, image_shape[1]/2

for label in np.arange(lim)[::-1]: # Need to go in reverse
    a = isophotes_table[label]['sma']
    b = a * (1-isophotes_table[label]['ellipticity'])
    theta = isophotes_table[label]['pa']*np.pi/180
    ap = EllipticalAperture(centre, a, b, theta)
    mask = ap.to_mask(method='center').to_image(image_shape).astype(bool)
    lookup_image[mask] = label+1 # Need to avoid label 0 as this is background

sigma_noise = np.where(np.isnan(sb_prof['sb err up'][:lim][not_nans & cut]), 
                       sb_prof['sb err down'][:lim][not_nans & cut], 
                       sb_prof['sb err up'][:lim][not_nans & cut])

# Precompute apertures for profile measurement when fitting
apertures = []
profile_smas = []
running_mask = np.zeros(image_shape, dtype=bool)
for i, isophote in enumerate(isophotes_table):
    aperture = EllipticalAperture(centre, isophote['sma'], isophote['sma']*(1-isophote['ellipticity']), isophote['pa']*np.pi/180)
    aperture_mask = aperture.to_mask(method='center').to_image(image_shape).astype(bool)
    # Remove any overlap with previous ellipses
    aperture_mask = aperture_mask & ~running_mask
    running_mask = running_mask | aperture_mask
    apertures.append(aperture_mask)
    profile_smas.append(0 if i == 0 else np.mean([isophotes_table[i]['sma'], isophotes_table[i-1]['sma']]))
profile_smas = np.array(profile_smas)

ellipse_coords = {}
for i, sma in enumerate(sb_prof['smas (pix)'][:lim][not_nans & cut]):
    # Find the corresponding aperture
    idx = np.argmin(np.abs(profile_smas - sma))
    ellipse_coords[i] = np.where(apertures[idx])

# Convert everything to jax arrays
a_jax = jnp.array(sb_prof['smas (pix)'][:lim][not_nans & cut])
sbs_jax = jnp.array(sb_prof['sbs'][:lim][not_nans & cut])
sigma_jax = jnp.array(sigma_noise)
lookup_image = jnp.array(lookup_image)
isophote_smas = jnp.array(isophotes_table['sma'][:lim])

"""
DEFINE SINGLE AND DOUBLE SERSIC MODELS
"""

def single_sersic(a, sb_e, n, a_e):
    """
    Single Sersic function
    """
    c = 2.5 * (0.86*n - 0.142)
    return sb_e + c * ((a/a_e)**(1/n) - 1)

def single_sersic_model(a, sb_e, n, a_e):
    """
    Function for use when fitting. Relies on a lot of pre-computed values, so cannot
    be used with generic `a` array. `a` must be sb_prof['smas (pix)'][:lim][not_nans & cut]
    """

    # Create the model image
    model_fluxes = sb2counts(single_sersic(isophote_smas, sb_e, n, a_e))
    lookup = jnp.concatenate([jnp.array([0]), model_fluxes])
    model_image = lookup[lookup_image]

    # Convolve image with the PSF
    model_convolved = jscipy.signal.fftconvolve(model_image, psf, mode='same')

    # Create profile
    convolved_profile = []
    for i in range(len(a)):
        point = jnp.median(model_convolved[ellipse_coords[i][0], ellipse_coords[i][1]])
        convolved_profile.append(point)
        
    convolved_profile_sbs = counts2sb(jnp.array(convolved_profile))

    return convolved_profile_sbs

def single_sersic_model_final(a, sb_e, n, a_e):
    """
    Generate the Sersic model convolved with the PSF and extract SB profile. `a`
    should be a subset of sb_prof['smas (pix)'] otherwise apertures won't be right
    (since they depend on the fitted isophotes).
    """
    # Create the model image
    model_fluxes = sb2counts(single_sersic(isophote_smas, sb_e, n, a_e))
    lookup = np.zeros(len(model_fluxes)+1)
    lookup[1:] = model_fluxes # Store fluxes at appropriate lookup image label index
    model_image = lookup[lookup_image]

    # Convolve image with the PSF
    model_convolved = fftconvolve(model_image, psf, mode='same')

    # Create profile
    convolved_profile = []
    for sma in a:
        idx = np.argmin(np.abs(profile_smas - sma))
        point = np.median(model_convolved[apertures[idx]])
        convolved_profile.append(point)
    convolved_profile_sbs = counts2sb(np.array(convolved_profile))

    return convolved_profile_sbs 

def double_sersic(a, sb_e1, n1, a_e1, sb_e2, n2, a_e2):
    sb1 = single_sersic(a, sb_e1, n1, a_e1)
    sb2 = single_sersic(a, sb_e2, n2, a_e2)
    return -2.5 * jnp.log10(10**(-0.4*sb1) + 10**(-0.4*sb2))

def double_sersic_model(a, sb_e1, n1, a_e1, sb_e2, n2, a_e2):
    """
    Generate the Sersic model SB profile convolved with the PSF
    a : array-like : semimajor axes at which to evaluate the generated profile (pix)
    sb_e : float : surface brightness at effective radius (mag/arcsec2)
    n : float : Sersic index
    a_e : effective radius (pix)
    """
    # Create the model image
    model_fluxes = sb2counts(double_sersic(isophote_smas, sb_e1, n1, a_e1, sb_e2, n2, a_e2))
    lookup = jnp.concatenate([jnp.array([0]), model_fluxes])
    model_image = lookup[lookup_image]

    # Convolve image with the PSF
    model_convolved = jscipy.signal.fftconvolve(model_image, psf, mode='same')

    # Create profile
    convolved_profile = []
    for i in range(len(a)):
        point = jnp.median(model_convolved[ellipse_coords[i][0], ellipse_coords[i][1]])
        convolved_profile.append(point)

    convolved_profile_sbs = counts2sb(jnp.array(convolved_profile))

    return convolved_profile_sbs 

def double_sersic_model_final(a, sb_e1, n1, a_e1, sb_e2, n2, a_e2):
    """
    Generate the Sersic model convolved with the PSF and extract SB profile. `a`
    should be a subset of sb_prof['smas (pix)'] otherwise apertures won't be right
    (since they depend on the fitted isophotes).
    """
    # Create the model image
    model_fluxes = sb2counts(double_sersic(isophote_smas, sb_e1, n1, a_e1, sb_e2, n2, a_e2))

    lookup = np.zeros(len(model_fluxes)+1)
    lookup[1:] = model_fluxes # Store fluxes at appropriate lookup image label index
    model_image = lookup[lookup_image]

    # Convolve image with the PSF
    model_convolved = fftconvolve(model_image, psf, mode='same')

    # Create profile
    convolved_profile = []
    for sma in a:
        idx = np.argmin(np.abs(profile_smas - sma))
        point = np.median(model_convolved[apertures[idx]])
        convolved_profile.append(point)
    convolved_profile_sbs = counts2sb(np.array(convolved_profile))

    return convolved_profile_sbs  

# Try and get an initial guess by estimating what the PSF will do to the data and run a quick curve_fit
# Guess that the PSF will make the internal point 2 mag brighter and be the same after 10 pixels
# sbs_guess = np.array(sb_prof['sbs'][:lim][not_nans & cut])
# sbs_guess[0] = sbs_guess[0]-2
# sbs_guess[-1] - sbs_guess[-1]+0.2

SBMIN = jnp.min(sbs_jax)-2
SBMAX = jnp.max(sbs_jax)+0.5
AMAX = a_jax[-1]

# guesses, pcov = curve_fit(single_sersic, a_jax, sbs_guess, bounds=([SBMIN, 0.3, 0], [SBMAX, 15, AMAX]))
# print(f'Init: {guesses[0]}, {guesses[1]}, {guesses[2]}')
# sb_e, n, a_e = guesses
sb_e = sb_prof['sbs'][~np.isnan(sb_prof['sbs'])][lim//3]
n = 4
a_e = sb_prof['smas (pix)'][lim//3]

# Perform the single Sersic fit
s_model = lmfit.Model(single_sersic_model)

p = s_model.make_params(sb_e=dict(value=sb_e,
                                min=SBMIN,
                                max=SBMAX
                        ),
                      n=dict(value=n,
                             min=0.3,
                             max=15),
                      a_e=dict(value=a_e, 
                               min=0,
                               max=AMAX+50)
                      )

s_result = s_model.fit(data=sb_prof['sbs'][:lim][not_nans & cut],
                   params=p,
                   a=sb_prof['smas (pix)'][:lim][not_nans & cut],
                   method='leastsq')

s_summary = s_result.summary()

a = sb_prof['smas (pix)'][:lim]
plt.errorbar(a[not_nans & cut], sb_prof['sbs'][:lim][not_nans & cut], yerr=(sb_prof['sb err up'][:lim][not_nans & cut], sb_prof['sb err down'][:lim][not_nans & cut]), c='k', fmt='.', label='Real data')
plt.errorbar(a[not_nans & ~cut], sb_prof['sbs'][:lim][not_nans & ~cut], yerr=(sb_prof['sb err up'][:lim][not_nans & ~cut], sb_prof['sb err down'][:lim][not_nans & ~cut]), c='k', markeredgecolor='k', markerfacecolor='w', fmt='.')
plt.errorbar(a[not_nans], sb_prof['sbs'][:lim][not_nans], yerr=(sb_prof['sb err up'][:lim][not_nans], sb_prof['sb err down'][:lim][not_nans]), c='k', fmt='', zorder=0)
sb_e = s_summary['best_values']['sb_e']
n = s_summary['best_values']['n']
a_e = s_summary['best_values']['a_e']

sb_e_unc = s_result.params['sb_e'].stderr
n_unc = s_result.params['n'].stderr
a_e_unc = s_result.params['a_e'].stderr

plt.plot(a[not_nans], single_sersic(a[not_nans], sb_e, n, a_e), linestyle='dashed', c='C0', label='Single Sersic unconvolved model')
plt.plot(a[not_nans], single_sersic_model_final(a[not_nans], sb_e, n, a_e), c='C0', label='Single Sersic convolved model')

lmfit.report_fit(s_result)
# fig = s_result.plot()
# fig.savefig('test.png')

len_data = len(sb_prof['sbs'][~np.isnan(sb_prof['sbs'])])-1
sb_e1 = sb_prof['sbs'][~np.isnan(sb_prof['sbs'])][len_data//3]
n1 = 4
a_e1 = sb_prof['smas (pix)'][lim//3]
sb_e2 = sb_prof['sbs'][~np.isnan(sb_prof['sbs'])][2*len_data//3]
n2 = 1.5
a_e2 = sb_prof['smas (pix)'][2*lim//3]

# Perform the double Sersic fit
d_model = lmfit.Model(double_sersic_model)

print(f'Init: {sb_e1}, {n1}, {a_e1}, {sb_e2}, {n2}, {a_e2}')

p = Parameters()
p.add('sb_e1', 
      value=sb_e1, 
      min=SBMIN,
      max=SBMAX)
p.add('n1', value=n1, min=0.3, max=15)
p.add('a_e1', value=a_e1, min=0, max=AMAX+50)
p.add('sb_diff', value=sb_e2-sb_e1-2.15*(n2-n1), min=1e-4)
p.add('n2', value=n2, min=0.3, max=15)
p.add('sb_e2', expr=f'sb_e1 + 2.15*(n2-n1) + sb_diff')
p.add('ae_diff', value=a_e2-a_e1, min=0)
p.add('a_e2', expr=f'a_e1+ae_diff')

d_result = d_model.fit(data=sb_prof['sbs'][:lim][not_nans & cut],
                   params=p,
                   a=sb_prof['smas (pix)'][:lim][not_nans & cut],
                   method='leastsq')

d_summary = d_result.summary()

sb_e1 = d_summary['best_values']['sb_e1']
n1 = d_summary['best_values']['n1']
a_e1 = d_summary['best_values']['a_e1']
sb_e2 = d_summary['best_values']['sb_e2']
n2 = d_summary['best_values']['n2']
a_e2 = d_summary['best_values']['a_e2']

lmfit.report_fit(d_result)

sb_e1_unc = d_result.params['sb_e1'].stderr
n1_unc = d_result.params['n1'].stderr
a_e1_unc = d_result.params['a_e1'].stderr
sb_e2_unc = d_result.params['sb_e2'].stderr
n2_unc = d_result.params['n2'].stderr 
a_e2_unc = d_result.params['a_e2'].stderr

SINGLE_BEST_FIT_PARAMS = [sb_e, n, a_e]
SINGLE_UNCS = [sb_e_unc, n_unc, a_e_unc]
DOUBLE_BEST_FIT_PARAMS = [sb_e1, n1, a_e1, sb_e2, n2, a_e2]
DOUBLE_UNCS = [sb_e1_unc, n1_unc, a_e1_unc, sb_e2_unc, n2_unc, a_e2_unc]

# Sometimes lmfit is unable to estimate uncertainties on the parameters for some reason
# Fall back on much wider priors
def single_sersic_model_sampler_backup(a, sb_obs, sb_err):
    # Define the priors on the parameters
    sb_e = numpyro.sample('sb_e', dist.Uniform(jnp.min(sbs_jax)-3, jnp.max(sbs_jax)+2))
    n = numpyro.sample('n', dist.TruncatedNormal(loc=4, scale=7, low=0.3, high=18))
    a_e = numpyro.sample('a_e', dist.Uniform(0, a_jax[-1]))
    sigma = numpyro.sample('sigma', dist.HalfNormal(0.2))

    convolved_profile_sbs = single_sersic_model(a, sb_e, n, a_e)
    numpyro.sample('Surface brightness', dist.Normal(convolved_profile_sbs, sigma), obs=sb_obs)

def single_sersic_model_sampler(a, sb_obs, sb_err):
    # Define the priors on the parameters
    sb_e = numpyro.sample('sb_e', dist.Normal(loc=SINGLE_BEST_FIT_PARAMS[0], scale=SINGLE_UNCS[0]))
    n = numpyro.sample('n', dist.Normal(loc=SINGLE_BEST_FIT_PARAMS[1], scale=SINGLE_UNCS[1]))
    a_e = numpyro.sample('a_e', dist.Normal(loc=SINGLE_BEST_FIT_PARAMS[2], scale=SINGLE_UNCS[2]))
    sigma = numpyro.sample('sigma', dist.HalfNormal(0.2))

    convolved_profile_sbs = single_sersic_model(a, sb_e, n, a_e)
    numpyro.sample('Surface brightness', dist.Normal(convolved_profile_sbs, sigma), obs=sb_obs)

def double_sersic_model_sampler_backup(a, sb_obs, sb_err):
    # Define the priors on the parameters
    sb_e1 = numpyro.sample('sb_e1', dist.Uniform(SBMIN, SBMAX))
    n1 = numpyro.sample('n1', dist.TruncatedNormal(loc=4, scale=7, low=0.2, high=18))
    a_e1 = numpyro.sample('a_e1', dist.Uniform(0, a_jax[-1]))
    n2 = numpyro.sample('n2', dist.TruncatedNormal(loc=4, scale=7, low=0.2))
    a_e2 = numpyro.sample('a_e2', dist.Uniform(a_e1, a_jax[-1]))
    sbe2_min = jnp.max(jnp.array([sb_e1, sb_e1 - 2.15 * n1 + 2.15*n2]))
    sb_e2 = numpyro.sample('sb_e2', dist.Uniform(sbe2_min, SBMAX))
    sigma = numpyro.sample('sigma', dist.HalfNormal(0.2))

    convolved_profile_sbs = double_sersic_model(a, sb_e1, n1, a_e1, sb_e2, n2, a_e2)
    numpyro.sample('Surface brightness', dist.Normal(convolved_profile_sbs, sigma), obs=sb_obs)

def double_sersic_model_sampler(a, sb_obs, sb_err):
    # Define the priors on the parameters
    sb_e1 = numpyro.sample('sb_e1', dist.Normal(loc=DOUBLE_BEST_FIT_PARAMS[0], scale=DOUBLE_UNCS[0]))
    n1 = numpyro.sample('n1', dist.Normal(loc=DOUBLE_BEST_FIT_PARAMS[1], scale=DOUBLE_UNCS[1]))
    a_e1 = numpyro.sample('a_e1', dist.Normal(loc=DOUBLE_BEST_FIT_PARAMS[2], scale=DOUBLE_UNCS[2]))
    sb_e2 = numpyro.sample('sb_e2', dist.Normal(loc=DOUBLE_BEST_FIT_PARAMS[3], scale=DOUBLE_UNCS[3]))
    n2 = numpyro.sample('n2', dist.Normal(loc=DOUBLE_BEST_FIT_PARAMS[4], scale=DOUBLE_UNCS[4]))
    a_e2 = numpyro.sample('a_e2', dist.Normal(loc=DOUBLE_BEST_FIT_PARAMS[5], scale=DOUBLE_UNCS[5]))

    sigma = numpyro.sample('sigma', dist.HalfNormal(0.2))

    convolved_profile_sbs = double_sersic_model(a, sb_e1, n1, a_e1, sb_e2, n2, a_e2)
    numpyro.sample('Surface brightness', dist.Normal(convolved_profile_sbs, sigma), obs=sb_obs)

plt.plot(a[not_nans], double_sersic(a[not_nans], sb_e1, n1, a_e1, sb_e2, n2, a_e2), linestyle='dashed', c='C3', label='Double Sersic unconvolved model')
plt.plot(a[not_nans], double_sersic_model_final(a[not_nans], sb_e1, n1, a_e1, sb_e2, n2, a_e2), c='C3', label='Double Sersic convolved model')
ylim = plt.ylim()
plt.plot(a[not_nans], single_sersic(a[not_nans], sb_e1, n1, a_e1), c='lightgray', linestyle='dotted')
plt.plot(a[not_nans], single_sersic(a[not_nans], sb_e2, n2, a_e2), c='lightgray', linestyle='dotted')
plt.ylim(ylim[::-1])
plt.legend()
plt.xlabel('SMA (pix)')
plt.ylabel('Surface brightness (mag arcsec^-2)')
plt.title(cluster_id)

if not os.path.exists(f'{folder}/sersic_fitting_all_points'):
    os.mkdir(f'{folder}/sersic_fitting_all_points')
plt.savefig(f'{folder}/sersic_fitting_all_points/sersic_fits_lmfit.png')
plt.close()

print(f'Single Sersic BIC = {s_summary["bic"]}')
print(f'Double Sersic BIC = {d_summary["bic"]}')

favoured_model = 'single' if s_summary['bic'] <= d_summary['bic'] else 'double'
print(favoured_model)

# Take the best model according to BIC (smallest BIC) and run MCMC
if favoured_model == 'single':
    # Initialise the kernel
    sampler = single_sersic_model_sampler if sb_e_unc is not None else single_sersic_model_sampler_backup
    kernel = NUTS(sampler, init_strategy=init_to_value(values={
        'sb_e': sb_e, 
        'n': n,
        'a_e': a_e,
        'sigma': 0.1,
    }))
else:
    sampler = double_sersic_model_sampler if sb_e1_unc is not None else double_sersic_model_sampler_backup
    kernel = NUTS(sampler, init_strategy=init_to_value(values={
        'sb_e1': sb_e1, 
        'n1': n1,
        'a_e1': a_e1,
        'sb_e2': sb_e2, 
        'n2': n2,
        'a_e2': a_e2,
        'sigma': 0.1
    }))

# Set up MCMC run
mcmc = MCMC(kernel, num_warmup=100, num_samples=200, num_chains=4)
mcmc.run(jax.random.PRNGKey(0), a_jax, sb_obs=sbs_jax, sb_err=sigma_jax,
         extra_fields=('num_steps', 'energy', 'accept_prob'))

mcmc.print_summary()
extra_fields = mcmc.get_extra_fields()
divergences = extra_fields['diverging'].sum()

print(f"Mean acceptance probability: {extra_fields['accept_prob'].mean():.3f}")

inference_data = az.from_numpyro(mcmc)
az.to_netcdf(inference_data, f'{folder}/sersic_fitting_all_points/mcmc_data.netcdf')
if favoured_model == 'single':
    az.plot_trace(inference_data, var_names=['sb_e', 'n', 'a_e'], compact=False)
else:
    az.plot_trace(inference_data, var_names=['sb_e1', 'n1', 'a_e1', 'sb_e2', 'n2', 'a_e2'], compact=False)
plt.savefig(f'{folder}/sersic_fitting_all_points/traceplot.png')
plt.close()

samples = az.extract(inference_data)
if favoured_model == 'single':
    chain_arr = np.column_stack([
        np.array(samples['sb_e']),
        np.array(samples['n']),
        np.array(samples['a_e']),
    ])
    fig = corner.corner(chain_arr, labels=['sb_e', 'n', 'a_e'], show_titles=True)

else:
    chain_arr = np.column_stack([
        np.array(samples['sb_e1']),
        np.array(samples['n1']),
        np.array(samples['a_e1']),
        np.array(samples['sb_e2']),
        np.array(samples['n2']),
        np.array(samples['a_e2']),
    ])
    fig = corner.corner(chain_arr, labels=['sb_e1', 'n1', 'a_e1', 'sb_e2', 'n2', 'a_e2'], show_titles=True)

fig.savefig(f'{folder}/sersic_fitting_all_points/cornerplot.png')
plt.close()

plt.errorbar(a[not_nans & cut], sb_prof['sbs'][:lim][not_nans & cut], yerr=(sb_prof['sb err up'][:lim][not_nans & cut], sb_prof['sb err down'][:lim][not_nans & cut]), c='k', fmt='.', label='Real data')
plt.errorbar(a[not_nans & ~cut], sb_prof['sbs'][:lim][not_nans & ~cut], yerr=(sb_prof['sb err up'][:lim][not_nans & ~cut], sb_prof['sb err down'][:lim][not_nans & ~cut]), c='k', markeredgecolor='k', markerfacecolor='w', fmt='.')
plt.errorbar(a[not_nans], sb_prof['sbs'][:lim][not_nans], yerr=(sb_prof['sb err up'][:lim][not_nans], sb_prof['sb err down'][:lim][not_nans]), c='k', fmt='', zorder=0)

if favoured_model == 'single':
    sb_e_fit = jnp.mean(np.array(samples['sb_e']))
    n_fit = jnp.mean(np.array(samples['n']))
    a_e_fit = jnp.mean(np.array(samples['a_e']))
    print(sb_e_fit, n_fit, a_e_fit)
    plt.plot(sb_prof['smas (pix)'][:lim][not_nans], single_sersic(jnp.array(sb_prof['smas (pix)'][:lim][not_nans]), sb_e_fit, n_fit, a_e_fit), linestyle='--', label='Unconvolved model', c='#0a64a8')
    convolved_fit = single_sersic_model_final(sb_prof['smas (pix)'][:lim][not_nans], sb_e_fit, n_fit, a_e_fit)
    ylim = plt.ylim()
else:
    sb_e1_fit = jnp.mean(np.array(samples['sb_e1']))
    n1_fit = jnp.mean(np.array(samples['n1']))
    a_e1_fit = jnp.mean(np.array(samples['a_e1']))
    sb_e2_fit = jnp.mean(np.array(samples['sb_e2']))
    n2_fit = jnp.mean(np.array(samples['n2']))
    a_e2_fit = jnp.mean(np.array(samples['a_e2']))
    print(sb_e1_fit, n1_fit, a_e1_fit)
    print(sb_e2_fit, n2_fit, a_e2_fit)
    plt.plot(sb_prof['smas (pix)'][:lim][not_nans], double_sersic(jnp.array(sb_prof['smas (pix)'][:lim][not_nans]), sb_e1_fit, n1_fit, a_e1_fit, sb_e2_fit, n2_fit, a_e2_fit), linestyle='--', label='Unconvolved model', c='#0a64a8')
    ylim = plt.ylim()
    plt.plot(sb_prof['smas (pix)'][:lim][not_nans], single_sersic(jnp.array(sb_prof['smas (pix)'][:lim][not_nans]), sb_e1_fit, n1_fit, a_e1_fit), linestyle='--', c='lightgray', zorder=0)
    plt.plot(sb_prof['smas (pix)'][:lim][not_nans], single_sersic(jnp.array(sb_prof['smas (pix)'][:lim][not_nans]), sb_e2_fit, n2_fit, a_e2_fit), linestyle='--', c='lightgray', zorder=0)
    convolved_fit = double_sersic_model_final(sb_prof['smas (pix)'][:lim][not_nans], sb_e1_fit, n1_fit, a_e1_fit, sb_e2_fit, n2_fit, a_e2_fit)
    
plt.plot(sb_prof['smas (pix)'][:lim][not_nans], convolved_fit, label='Convolved model', c='#0a64a8')
plt.ylim(ylim[::-1])
plt.legend()
plt.xlabel('SMA (pix)')
plt.ylabel('Surface brightness (mag arcsec^-2)')
plt.title(cluster_id)
plt.savefig(f'{folder}/sersic_fitting_all_points/final_fit.png')
plt.close()
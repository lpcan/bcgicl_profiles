from astropy.cosmology import FlatLambdaCDM
from astropy.io import ascii
from astropy.stats import sigma_clipped_stats
from astropy.table import Table
import astropy.units as u
from matplotlib.patches import FancyArrowPatch
import matplotlib.pyplot as plt
import numpy as np
import os
from photutils.aperture import EllipticalAperture
import warnings

cosmo = FlatLambdaCDM(H0=70, Om0=0.3)

def create_profile(subtracted, all_masks, final_isophotes_tbl, output_dir, save_output=True, centre=None):
    subtracted_masked = np.where(all_masks, np.nan, subtracted)

    if output_dir is not None and os.path.exists(f'{output_dir}/constant_background_points.npy'):
        background = np.load(f'{output_dir}/constant_background_points.npy')
        if len(background.shape) == 1:
            const_background_uncertainty = np.abs(background[1])
        else:
            const_background_uncertainty = np.abs(np.max(background[1]) - np.min(background[1]))
    else:
        const_background_uncertainty = 0

    print(f"Bkg unc = {const_background_uncertainty}")

    # Define the apertures based on the ellipses
    apertures = []
    running_mask = np.zeros(subtracted.shape, dtype=bool)

    if centre is None:
        centre = (final_isophotes_tbl[0]['x0'], final_isophotes_tbl[0]['y0'])

    for i, isophote in enumerate(final_isophotes_tbl):
        if final_isophotes_tbl['pa'].unit is None:
            pa = isophote['pa'] * u.deg 
        else:
            pa = isophote['pa']
        aperture = EllipticalAperture(centre, isophote['sma'], isophote['sma']*(1-isophote['ellipticity']), pa)
        aperture_mask = aperture.to_mask(method='center').to_image(subtracted.shape).astype(bool)
        
        # Remove any overlap with previous ellipses
        aperture_mask = aperture_mask & ~running_mask
        running_mask = running_mask | aperture_mask
        apertures.append(aperture_mask)

    # Sigma clipped statistics within each aperture
    medians = []
    smas = []
    aperture_errors = []
    sigmas = []
    sigma_poissons = []
    sigma_skys = []
    counts = []
    bin_rmss = []
    
    sky_rms = np.sqrt(np.nanmean((subtracted_masked)**2))
    stddev = sigma_clipped_stats(subtracted_masked)[2]
    sb_lim = -2.5 * np.log10(3*stddev/(0.168 * 10)) + 27 #Roman+20(galactic cirri, Appendix A)

    for i, aperture in enumerate(apertures):
        # Construct a mask for this aperture
        current_ap = np.ma.array(subtracted, mask=(all_masks | ~aperture))
        # print(current_ap.compressed())
        # Find median
        mean, median, std = sigma_clipped_stats(current_ap)
        medians.append(median)

        if i == 0:
            sma = final_isophotes_tbl['sma'][i] / 2
        else:
            sma = (final_isophotes_tbl['sma'][i]+final_isophotes_tbl['sma'][i-1]) / 2
        smas.append(sma)
        
        # Error within this aperture
        bin_rms = np.sqrt(np.mean((median - current_ap.flatten())**2))
        sigma_poisson = bin_rms / np.sqrt(current_ap.count())
        sigma_sky = sky_rms / np.sqrt(current_ap.count())
        sigma = np.sqrt(sigma_poisson**2 + sigma_sky**2 + const_background_uncertainty**2)
        up = median + sigma
        down = median - sigma
        with np.errstate(all='ignore'):
            sb_error_down = -2.5*np.log10(median / up) # "upper error" in counts is "lower error" in SBs
            sb_error_up = -2.5*np.log10(down / median)
        aperture_errors.append([sb_error_down, sb_error_up])
        sigmas.append(sigma)
        sigma_poissons.append(sigma_poisson)
        sigma_skys.append(sigma_sky)
        counts.append(current_ap.count())
        bin_rmss.append(bin_rms)
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        smas = np.array(smas)
        medians = np.array(medians)
        aperture_sbs = 2.5 * np.log10(63095734448.0194 / medians) + 5 * np.log10(0.168)
        aperture_errors = np.array(aperture_errors).T 
        sigmas = np.array(sigmas)
        sigma_poissons = np.array(sigma_poissons)
        sigma_skys = np.array(sigma_skys)
        counts = np.array(counts)
        bin_rmss = np.array(bin_rmss)

    sb_error_up = np.where(np.isnan(aperture_errors[1]), np.abs(aperture_sbs - np.nanmax(aperture_sbs))+1, aperture_errors[1])
    sb_error_down = np.where(np.isnan(aperture_errors[0]), np.abs(aperture_sbs - np.nanmin(aperture_sbs))+1, aperture_errors[0])
    
    sb_prof = Table()
    sb_prof['smas (pix)'] = smas
    sb_prof['counts'] = medians
    sb_prof['count err'] = sigmas
    sb_prof['sbs'] = aperture_sbs
    sb_prof['sb err up'] = aperture_errors[1]
    sb_prof['sb err down'] = aperture_errors[0]
    sb_prof['bin rms'] = bin_rmss
    sb_prof['sigma poisson'] = sigma_poissons
    sb_prof['sigma sky'] = sigma_skys
    sb_prof['N valid'] = counts
    sb_prof['sb_lim'] = np.ones_like(smas) * sb_lim

    if save_output:
        sb_prof.write(f'{output_dir}/sb_prof.tbl', format='ascii', overwrite=True)

    return sb_prof

def plot_profile(sb_prof, output_dir, cluster_z, alt_prof=None):
    aperture_sbs = sb_prof['sbs']
    sb_lim = sb_prof['sb_lim'][0]
    smas = sb_prof['smas (pix)']
    sb_error_up = sb_prof['sb err up']
    sb_error_down = sb_prof['sb err down']
    medians = sb_prof['counts']
    sigmas = sb_prof['count err']

    # Check for unshredded alternate profile
    if alt_prof is not None:
        sb_prof['alt_prof'] = alt_prof['sbs']
        alt_prof = alt_prof['sbs']
        # Modify sb errors to accommodate
        alt_sb_up = np.where((alt_prof - aperture_sbs) > 0, (alt_prof - aperture_sbs), 0)
        alt_sb_down = np.where((alt_prof - aperture_sbs) < 0, -(alt_prof - aperture_sbs), 0)
        sb_error_up = np.nanmax([sb_error_up, alt_sb_up], axis=0)
        sb_error_down = np.nanmax([sb_error_down, alt_sb_down], axis=0)

        # Save the alternate profile
        sb_prof.write(f'{output_dir}/sb_prof.tbl', format='ascii', overwrite=True)

    plt.figure(figsize=(8,4))
    final_idx = np.where(aperture_sbs < sb_lim)[0][-1]
    smas_to_plot = smas[:final_idx+1]
    sbs_to_plot = np.where((aperture_sbs < sb_lim) | np.isnan(medians), aperture_sbs, sb_lim)[:final_idx+1]
    valid = (sbs_to_plot < sb_lim) | np.isnan(medians[:final_idx+1])

    # Optionally also plot the alternate profile
    if alt_prof is not None:
        # Only plot where the two profiles differ
        alt_valid = np.where(alt_prof != aperture_sbs, True, False)
        alt_valid[final_idx+1:] = 0
        plt.plot((smas * 0.168)[alt_valid], alt_prof[alt_valid], 'o', markersize=3, markeredgecolor='C0', markerfacecolor='white', label='Possibly overmasked (likely shredded BCG)')

    plt.plot((smas_to_plot * 0.168), sbs_to_plot, '.', c='C0', label='Possibly undermasked (no BCG hot masking)') # Label only shown when alt prof is not None
    arrows = [FancyArrowPatch((sma * 0.168,sb_lim), (sma * 0.168,sb_lim+0.8), arrowstyle='-|>', color='C0', mutation_scale=10) for sma in smas_to_plot[~valid]]
    for arrow in arrows:
        plt.gca().add_patch(arrow)
    plt.plot((smas_to_plot * 0.168), sbs_to_plot, c='C0', zorder=0)

    ups = aperture_sbs[:final_idx+1]+sb_error_up[:final_idx+1]
    maxlim = np.nanmax(ups+1)
    maxlim = max(maxlim+1, sb_lim+1)
    ups = np.where(np.isnan(ups) & ~np.isnan(medians[:final_idx+1]), maxlim+1, ups) 
    downs = np.nanmin([np.ones_like(smas_to_plot)*sb_lim,(aperture_sbs[:final_idx+1]-sb_error_down[:final_idx+1])], axis=0)
    downs = np.where(~np.isnan(medians[:final_idx+1]), downs, np.nan)
    plt.fill_between((smas_to_plot * 0.168), ups, downs, color='C0', alpha=0.4)
    plt.axhline(sb_lim, linestyle='--', color='k', zorder=0)
    ylim = plt.ylim()
    plt.ylim(maxlim, ylim[0])
    plt.xlabel('SMA (arcsec)')
    plt.ylabel('Surface brightness (mag / arcsec$^2$)')

    if alt_prof is not None:
        plt.legend()

    def asec2kpc(x):
        return (x / cosmo.arcsec_per_kpc_proper(cluster_z)).value

    def kpc2asec(x):
        return (x * cosmo.arcsec_per_kpc_proper(cluster_z)).value

    secax = plt.gca().secondary_xaxis('top', functions=(asec2kpc, kpc2asec))
    secax.set_xlabel('SMA (kpc)')
    plt.savefig(f'{output_dir}/10_sbprofile.png', bbox_inches='tight')

    plt.close()

    plt.figure(figsize=(8,4))
    plt.plot((smas * 0.168), medians, '.-')
    plt.fill_between((smas * 0.168), (medians+sigmas), (medians-sigmas), color='C0', alpha=0.4)
    plt.xlim(0,np.max((smas * 0.168))+10)
    plt.axhline(0, linestyle='--', color='k')
    ymin = np.nanmin([np.min(medians-sigmas), -0.04])
    plt.ylim(ymin, 0.04)
    plt.xlabel('SMA (arcsec)')
    plt.ylabel('Counts')

    secax = plt.gca().secondary_xaxis('top', functions=(asec2kpc, kpc2asec))
    secax.set_xlabel('SMA (kpc)')
    plt.savefig(f'{output_dir}/11_countsprofile.png', bbox_inches='tight')

    plt.close()
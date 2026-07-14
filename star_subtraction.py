# Model all stars within a cutout and create a giant figure with the results
from astropy.io import ascii, fits
from astropy.convolution import Gaussian2DKernel, convolve
from astropy.coordinates import SkyCoord
from astropy.cosmology import FlatLambdaCDM
from astropy.nddata.utils import Cutout2D, NoOverlapError
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS
from astropy.wcs.utils import skycoord_to_pixel, pixel_to_skycoord
import astropy.units as u
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.gridspec import GridSpec
import matplotlib.pyplot as plt
import os
from photutils.aperture import CircularAnnulus, CircularAperture
from photutils.centroids import centroid_1dg
from photutils.segmentation import detect_threshold, detect_sources, deblend_sources
import pickle
from regions import Regions, PixCoord, RectanglePixelRegion, CirclePixelRegion, CircleSkyRegion
from scipy.optimize import minimize_scalar
from scipy.stats import gaussian_kde
import sys
import warnings

import time
from unagi import hsc
from unagi.task import hsc_cutout

from psf_utils import Patchs, SecImData

results_dir = 'data/star_modelling_results'
cosmo = FlatLambdaCDM(H0=70, Om0=0.3)

class Psf:
    def __init__(self, filepath='data/HSC_PSF_r.fits'):
        self.filepath = filepath 
        self.psf_template = fits.open(filepath)[1].data

        # Calculate the PSF profile
        psf_center = [int(self.psf_template.shape[0] / 2)+1, int(self.psf_template.shape[1] / 2)+1]
        r_in = 1
        r_out = 1500 # Cristina uses 450, Alice uses 1500
        step = 20 # Cristina uses 20, Alice uses 5
        r = np.logspace(np.log10(r_in), np.log10(r_out+step), int((r_out+step-r_in)/step))

        # Define the apertures
        psf_ap = []
        for i in range(len(r) - 1):
            psf_ap.append(CircularAnnulus(psf_center, r_in=r[i], r_out=r[i+1]))

        # Extract profile
        psf_profile = []
        for psf_annulus in psf_ap:
            # For the PSF image
            sec_data = SecImData(psf_annulus, self.psf_template, method='center')
            if len(sec_data) > 0:
                median = sigma_clipped_stats(sec_data, sigma=3)[1]
                psf_profile.append(median)
            else:
                psf_profile.append(np.nan)

        self.profile = np.array(psf_profile)
        self.r = r[:-1] + np.diff(r) / 2
        self.psf_ap = psf_ap

    def scale_psf(self, star):
        print('Scaling PSF...')
        scale_factor_dist = []
        scale_factor = 0
        n_bsiter = 2000

        img_profile = star.profile 
        selected = star.selected

        if scale_factor == 0:
            for _ in range(n_bsiter):
                l = len(img_profile[selected])
                s = int(l * 0.68)
                index = np.random.randint(0, l, size=s)

                def objective_function(a):
                    # Optimize scale factor for a randomly pulled 2/3 of the profile      
                    random_selection = img_profile[selected][index]
                    random_psf_selection = self.profile[selected][index]
                    return np.nansum(np.square((random_selection - a * random_psf_selection) * self.r[selected][index]))

                res = minimize_scalar(objective_function)
                scale_factor_dist.append(res.x)

            try:
                kde = gaussian_kde(scale_factor_dist)
                mode = scale_factor_dist[np.argmax(kde.evaluate(scale_factor_dist))]
                print(f'Mode is {mode}, median is {np.median(scale_factor_dist)}')

                scale_factor = mode
            except np.linalg.LinAlgError:
                print(f"Couldn't calculate KDE, using median instead.")
                scale_factor = np.median(scale_factor_dist)

        return scale_factor, scale_factor_dist
    
class Star:
    def __init__(self, star_coord, file=None):
        self.coord = star_coord
        if file is not None:
            self.file = file
        else:
            self.file = self.get_star_cutout(star_coord)
        
        if self.file is not None:
            self.original_cutout = self.file[1].data
            self.cutout = self.file[1].data
            wcs = WCS(self.file[1].header)
            self.pix_coord = skycoord_to_pixel(star_coord, wcs)
            
            # Set up parameters that will later be calculated by other functions
            self.hsc_mask = None
            self.stamp_bounds = []
            self.other_stars_mask = None
            self.star_bitmask = None
            self.fit_params = {}
            self.deblended = None
            self.unmasked = None
            self.mask_star_unmasked = None
            self.combined_mask = None
            self.cmap = None
            self.selected = []
        
    def get_star_cutout(self, star_coord, testing=False):
        # Download cutout for this star and display cutout
        pdr2 = hsc.Hsc(dr='pdr2', rerun='pdr2_dud')
        try:
            star_file = hsc_cutout(star_coord, cutout_size=336*u.arcsec, filters='r', archive=pdr2,
                                use_saved=True, verbose=True, save_output=testing, mask=True)
        except Exception as e:
            print(f'Could not download cutout: {e}')
            star_file = None
        
        return star_file
    
    def subtract_other_stars(self, done_coords, scale_factors, psf):
        subtracted, scattered_light = subtract_from_cutout(self.file, done_coords, scale_factors, psf)
        self.cutout = subtracted
        return scattered_light

    def make_hsc_mask(self, regs):
        wcs = WCS(self.file[1].header)
        other_stars_reg, spikes_reg, circle_reg = regs
        if spikes_reg is not None:
            bbox = spikes_reg.to_pixel(wcs).bounding_box
            # To cover for the case where there is only one spike in the mask for whatever reason...
            bbox_middle = np.mean([bbox.ixmax, bbox.ixmin]), np.mean([bbox.iymax, bbox.iymin])
            maxlen = max([bbox.ixmax-bbox.ixmin, bbox.iymax-bbox.iymin])
            ixmin, ixmax = int(bbox_middle[0] - maxlen/2), int(bbox_middle[0] + maxlen/2)
            iymin, iymax = int(bbox_middle[1] - maxlen/2), int(bbox_middle[1] + maxlen/2)
        else:
            # Can't make a bounding box, just make an arbitrary small ish cutout
            bbox_middle = self.cutout.shape[0]//2, self.cutout.shape[1]//2
            ixmin, ixmax = int(bbox_middle[0] - 500), int(bbox_middle[0] + 500)
            iymin, iymax = int(bbox_middle[1] - 500), int(bbox_middle[1] + 500)
        self.stamp_bounds = (ixmin, ixmax, iymin, iymax)
        self.other_stars_mask = other_stars_reg.to_pixel(wcs).to_mask().to_image(self.cutout.shape).astype(bool)

        self.star_bitmask = np.array(self.file[2].data).astype(int)
        # Mask out pixels that are flagged as bad or no data
        star_mask = ((self.star_bitmask & (1 << 0)) | (self.star_bitmask & (1 << 8))).astype(bool)
        # Make sure nothing on the central star is masked otherwise problems with unmasking
        if circle_reg is not None:
            circle_mask = ~(circle_reg.to_pixel(wcs).to_mask().to_image(self.cutout.shape).astype(bool))
        else:
            circle_mask = np.ones_like(star_mask)
        star_mask = star_mask | self.other_stars_mask
        star_mask = star_mask & circle_mask
        
        self.hsc_mask = star_mask
        return star_mask
    
    def make_star_mask(self, input_mask):
        print('Creating cold mask...')
        # Create and display the cold mask
        kernel = Gaussian2DKernel(5) # cold kernel sigma = 5 pixels
        kernel.normalize()
        convolved = convolve(self.cutout, kernel)

        threshold = detect_threshold(self.cutout, mask=input_mask, nsigma=1.1)
        segm = detect_sources(convolved, threshold, mask=input_mask, npixels=40)
        sources = deblend_sources(convolved, segm, npixels=40)
        deblended = sources.data

        # Unmask the star
        star_x, star_y = self.pix_coord
        star_labels = [deblended[int(star_y), int(star_x)]]
        dither_factor = 10
        # Pick up other labels that are very close by in case the star got shredded
        star_labels.append(deblended[int(star_y)+dither_factor][int(star_x)])
        star_labels.append(deblended[int(star_y)-dither_factor][int(star_x)])
        star_labels.append(deblended[int(star_y)][int(star_x)+dither_factor])
        star_labels.append(deblended[int(star_y)][int(star_x)-dither_factor])

        unmasked = deblended.copy()
        for i in range(len(star_labels)):
            unmasked = np.where(unmasked==star_labels[i],0,unmasked)

        # Convolve and expand the cold mask
        cold_mask = deblended
        kernel = Gaussian2DKernel(2)
        cold_mask_conv = convolve(cold_mask, kernel)
        unmasked_conv = convolve(unmasked, kernel)

        print('Creating hot mask...')
        # Create the hot mask
        kernel = Gaussian2DKernel(5)
        convolved = convolve(self.cutout, kernel)
        cold_mask_input = cold_mask != 0
        unsharp = self.cutout - convolved
        patches = Patchs(unsharp, 1800)
        # Detect and deblend within each patch
        hot_mask = np.zeros(np.shape(unsharp))
        for patch in patches:
            input_mask = (cold_mask_input[patch] | self.hsc_mask[patch])
            thresh = detect_threshold(unsharp[patch], nsigma=1.1, mask=input_mask)
            if not np.all(input_mask): # Don't segment a fully masked patch
                segm = detect_sources(unsharp[patch], thresh, npixels=7, mask=input_mask)
                if segm != None: # Don't deblend if segmentation failed
                    hot_mask[patch] = deblend_sources(unsharp[patch], segm, npixels=7).data
        # Expand
        kernel = Gaussian2DKernel(1, x_size=3, y_size=3)
        hot_mask_conv = convolve(hot_mask, kernel)

        # Create final combined mask
        mask_star_unmasked = (unmasked_conv + hot_mask_conv) != 0
        # Edit star mask to mask saturated and no data pixels on central star (mask saturation spike)
        bitmask = self.file[2].data.astype(int)
        spike_mask = ((bitmask & (1 << 1)) | (bitmask & (1 << 8))).astype(bool)
        self.hsc_mask = self.hsc_mask | spike_mask
        mask_star_unmasked = mask_star_unmasked | self.hsc_mask
        combined_mask = (cold_mask_conv + hot_mask_conv) != 0
        combined_mask = combined_mask | self.hsc_mask

        self.deblended = deblended
        self.unmasked = unmasked
        self.mask_star_unmasked = mask_star_unmasked
        self.combined_mask = combined_mask
        self.cmap = sources.cmap

    def measure_star_profile(self, all_masks):
        fitting_image = np.ma.masked_array(self.cutout, all_masks)
        # Calculate fmin - based on the not subtracted cutout...?
        _, median, rms = sigma_clipped_stats(self.original_cutout, all_masks)
        # f_min = 3*median
        f_min = rms

        self.fit_params['f_min'] = f_min

        r_in = 1
        r_out = 1500 # Cristina uses 450, Alice uses 1500
        step = 20 # Cristina uses 20, Alice uses 5
        r = np.logspace(np.log10(r_in), np.log10(r_out+step), int((r_out+step-r_in)/step))

        img_ap = []
        for i in range(len(r) - 1):
            img_ap.append(CircularAnnulus(self.pix_coord, r_in=r[i], r_out=r[i+1]))
            
        # Extract profile
        img_profile = []

        # Try with/without masking out the star spikes
        for img_annulus in img_ap:
            # For the star image
            mask = img_annulus.to_mask(method='center')
            if mask.cutout(fitting_image) is not None:
                # Annulus has overlap with image
                sec_data = SecImData(img_annulus, fitting_image, method='center')
                if len(sec_data) > 0:
                    median = sigma_clipped_stats(sec_data, sigma=3)[1]
                else:
                    median = np.nan
                img_profile.append(median)
            else:
                img_profile.append(np.nan)
        
        r = r[:-1] + np.diff(r) / 2
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            img_profile = np.array(img_profile)

        saturation_level = np.nanmax(img_profile)
        f_max = 0.5 * saturation_level
        selected = (img_profile < f_max) & (img_profile > f_min)# & (r > 20)
        self.selected = selected
        self.fit_params['f_max'] = f_max 
        if len(r[selected]) != 0:
            self.fit_params['r_min'] = r[selected][0]
            self.fit_params['r_max'] = r[selected][-1]
        else:
            self.fit_params['r_min'] = 20
            self.fit_params['r_max'] = 20

        self.fit_params['img_profile'] = img_profile
        self.profile = img_profile

        return img_profile

def LogNorm(vmin, vmax):    
    from astropy.visualization import LogStretch
    from astropy.visualization.mpl_normalize import ImageNormalize
    
    return ImageNormalize(vmin=vmin, vmax=vmax, stretch=LogStretch())

def plot_star_modelling(cluster_file, star, fit_masks, scale_factor, scale_factor_dist, stars_px, psf):
    # Set up figure
    fig = plt.figure(layout='constrained', figsize=(9,15))
    gs = GridSpec(5, 3, figure=fig)
    
    print('Initial display functions')
    # Show where the star is in the cutout
    wcs = WCS(cluster_file[1].header)
    star_px = skycoord_to_pixel(star.coord, wcs)
    ax = fig.add_subplot(gs[0,0])
    cluster_cutout = cluster_file[1].data
    ax.imshow(cluster_cutout, norm='asinh', vmin=0, vmax=10)
    ax.scatter(stars_px[0], stars_px[1], edgecolor='gray', facecolor='none')
    ax.scatter(star_px[0], star_px[1], edgecolor='r', facecolor='none')

    ax = fig.add_subplot(gs[0,1])
    ax.imshow(star.cutout, norm='asinh', vmin=0, vmax=10)

    ixmin, ixmax, iymin, iymax = star.stamp_bounds

    ax = fig.add_subplot(gs[0,2])
    ax.imshow(star.cutout[iymin:iymax, ixmin:ixmax], norm='asinh', vmin=0, vmax=10)

    ax = fig.add_subplot(gs[1,0])
    ax.imshow(star.deblended, cmap=star.cmap, interpolation='none')
    ax = fig.add_subplot(gs[1,1])
    ax.imshow(star.deblended[iymin:iymax, ixmin:ixmax], cmap=star.cmap, interpolation='none')

    ax = fig.add_subplot(gs[1,2])
    ax.imshow(star.unmasked[iymin:iymax, ixmin:ixmax], cmap=star.cmap, interpolation='none')

    ax = fig.add_subplot(gs[2,0])
    ax.imshow(star.hsc_mask, cmap='gray', interpolation='none')
    ax = fig.add_subplot(gs[2,1])
    ax.imshow(star.mask_star_unmasked, cmap='gray', interpolation='none')
    ax = fig.add_subplot(gs[2,2])
    ax.imshow(star.cutout[iymin:iymax, ixmin:ixmax] 
                * ~star.mask_star_unmasked[iymin:iymax, ixmin:ixmax], norm='asinh', vmin=0, vmax=10)
    
    ax = fig.add_subplot(gs[3,0])
    fitting_image = np.ma.array(star.cutout, mask=fit_masks)
    ax.imshow(fitting_image, cmap='viridis', norm=LogNorm(vmin=0, vmax=10), interpolation='none') 
    ax.scatter(star.pix_coord[0], star.pix_coord[1], c='r', marker='.')
    ax.set_xlim(ixmin, ixmax)
    ax.set_ylim(iymin, iymax)

    ap_cutout = psf.psf_ap[-1].to_mask(method='exact').cutout(psf.psf_template)
    ax = fig.add_subplot(gs[3,1])
    ax.imshow(ap_cutout, cmap='viridis', norm=LogNorm(vmin=0, vmax=0.00001))
    x_c,y_c = ap_cutout.shape[0]/2, ap_cutout.shape[1]/2
    # Show inner and outer apertures
    circ_int = CircularAperture([x_c,y_c], psf.psf_ap[0].r_in)
    circ_int.plot(ax=ax,ls='--',color='r')
    circ_int = CircularAperture([x_c,y_c], psf.psf_ap[-1].r_out)
    circ_int.plot(ax=ax,ls='--',color='r')
    ax.set_xticks([])
    ax.set_yticks([])

    # Histogram of scale factors
    ax = fig.add_subplot(gs[3,2])
    ax.hist(scale_factor_dist,bins='auto')
    ax.axvline(scale_factor, color='r', ls='--')

    # Profiles
    f_max = star.fit_params['f_max']
    f_min = star.fit_params['f_min']
    ax = fig.add_subplot(gs[4,:])
    ax.plot(psf.r, star.profile, '-o', markersize=2, label='Star profile')
    ax.plot(psf.r, psf.profile*scale_factor, '-o', markersize=2, label='PSF profile')
    ax.axhline(f_max, ls='--', color='k')
    ax.axhline(f_min, ls='--', color='k')
    ax.legend()
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim([1, psf.r[-1]+30])
    ax.set_xlabel('Radius (pix)')
    ax.set_ylabel('Median count in aperture')

    return fig

from scipy.ndimage import shift
def subtract_from_cutout(target_hdu, star_coords, star_scale_factors, psf):
    target_cutout = target_hdu[1].data
    wcs = WCS(target_hdu[1].header)

    # Create a blank plane for the scattered light
    scattered_light = np.zeros_like(target_cutout)

    # For each star coordinate, add the scattered light contribution
    for star_coord, scale_factor in zip(star_coords, star_scale_factors):
        # Scale the PSF profile for this star
        scaled_psf = psf.psf_template * scale_factor
        centre_r, centre_c = scaled_psf.shape[0]/2, scaled_psf.shape[1]/2

        if max(target_cutout.shape) > max(scaled_psf.shape):
            # Handle the case where the cutout is larger than the PSF. For shifting to work, scaled_psf needs to be the larger of the two
            scaled_psf = Cutout2D(scaled_psf, (centre_c, centre_r), size=(max(target_cutout.shape), max(target_cutout.shape)), mode='partial', fill_value=0).data
            centre_r, centre_c = scaled_psf.shape[0]/2, scaled_psf.shape[1]/2

        # Pixel coordinates of the star in target frame - x,y order which is opposite to row,column order of indexing
        star_c, star_r = skycoord_to_pixel(star_coord, wcs)

        # Shift the model to the pixel location of the star in the target cutout frame
        r_shift = star_r - centre_r
        c_shift = star_c - centre_c

        shifted_psf = shift(scaled_psf, (r_shift, c_shift))
        # Cut the scattered light plane shape out. (0,0) is now aligned because of the shift
        scattered_light += shifted_psf[:target_cutout.shape[0], :target_cutout.shape[1]]

    subtracted = target_cutout - scattered_light

    return subtracted, scattered_light


def get_regs(star_coord, wcs, as_list=False, radius=8):
    # Get all the coordinates listed in the regions file, and find the ones that are
    # close ish to our cutout (optionally pass radius in arcminutes, otherwise, just guess 8)

    star_pix_coord = skycoord_to_pixel(star_coord, wcs)
    
    ras = []; decs = []

    # with open('data/dud_star_masks.reg') as f:
    with open('data/new_S18Amask_r.reg') as f:
        for line in f:
            if 'circle' in line or 'box' in line:
                radec = line.split('(')[1].split(',')[0:2]
                ras.append(radec[0])
                decs.append(radec[1])

    ras = np.array(ras).astype(float)
    decs = np.array(decs).astype(float)

    coords = SkyCoord(ras, decs, unit='deg')

    seps = star_coord.separation(coords)
    lt_10 = np.argwhere((seps < radius * u.arcmin)).squeeze()
    lt_10 = set(list(lt_10))

    valid_regs = ''
    # Just pull out these from the file
    with open('data/new_S18Amask_r.reg') as f:
    # with open('data/dud_star_masks.reg') as f:
        for i,line in enumerate(f):
            if i < 6:
                valid_regs += line
            elif i-6 in lt_10:
                valid_regs += line

    regions = Regions.parse(valid_regs, format='ds9')

    # Find the spike for the central star
    star_pix_coord = skycoord_to_pixel(star_coord, wcs)
    if as_list:
        spikes_reg = []
        other_stars_reg = []
        circle_reg = []

        for reg in regions:
            pix_reg = reg.to_pixel(wcs)
            if PixCoord(*star_pix_coord) in pix_reg:
                if isinstance(pix_reg, RectanglePixelRegion):
                    spikes_reg.append(reg)
                else:
                    circle_reg.append(reg)
            else:
                other_stars_reg.append(reg)
    else:
        spikes_reg = None
        other_stars_reg = None
        circle_reg = None

        for reg in regions:
            pix_reg = reg.to_pixel(wcs)
            if PixCoord(*star_pix_coord) in pix_reg:
                if isinstance(pix_reg, RectanglePixelRegion) and spikes_reg is None:
                    spikes_reg = reg
                elif isinstance(pix_reg, RectanglePixelRegion):
                    spikes_reg = spikes_reg | reg
                elif circle_reg is None:
                    circle_reg = reg
                else:
                    circle_reg = circle_reg | reg
            elif other_stars_reg is None:
                other_stars_reg = reg
            else:
                other_stars_reg = other_stars_reg | reg

    return other_stars_reg, spikes_reg, circle_reg

def main(sample, cluster_id):
    pdr2 = hsc.Hsc(dr='pdr2', rerun='pdr2_dud')
    psf = Psf('data/HSC_PSF_r.fits')

    # Need to do different loading things depending on whether we are using a CAMIRA
    # cluster or a GAMA cluster

    if sample == 'camira':
        # Check whether there is a corresponding GAMA group
        overlap_dict = {7:400030,
                        19:400032,
                        21:400039,
                        0:400045,
                        15:400049,
                        22:400108,
                        26:400109,
                        17:400119,
                        20:400143,
                        18:400221,
                        9:400256,
                        14:400386}
        if cluster_id in overlap_dict:
            print(f'Overlap with GAMA sample, you should use gama {overlap_dict[cluster_id]} instead.')
            # sys.exit()

        # Get coords, R200, and z
        table = ascii.read('data/camira_final.tbl')[:125]
        cluster = table[table['ID'] == cluster_id][0]
        ra, dec = cluster['RA [deg]'], cluster['Dec [deg]']
        coord = SkyCoord(ra, dec, unit='deg')
        z = cluster['BCG redshift'] if cluster['BCG redshift'] != -1 else cluster['z_cl']

        m200 = 3e14 * np.exp(1/0.83 * (np.log(cluster['Richness']) - 3.36 + 0.2 * np.log((1+z)/1.6) - 3.5 * np.log((1+z)/1.6)**2)) # Msun - Viola 2015
        sigma = np.cbrt(1/(1.2e15) * np.sqrt(0.7 + 0.3*(1+z)**3) * m200) # in 1000kms-1 - Oliva-Altamirano 2017
        r200 = 1.73 * sigma * 1 / np.sqrt(0.7 + 0.3*(1+z)**3) * u.Mpc # in Mpc - Oliva-Altamirano 2017

        r200_asec = (r200 * cosmo.arcsec_per_kpc_proper(z)).to(u.arcsec)

    if sample == 'gama':
        table = ascii.read('data/gama_valid_images.tbl')
        cluster = table[table['GroupID'] == cluster_id][0]
        ra, dec = cluster['IterCenRA'], cluster['IterCenDec']
        coord = SkyCoord(ra, dec, unit='deg')
        z = cluster['IterCenZ']
        sigma = cluster['VelDisp'] / 1000 # in 100 km s-1
        r200 = 1.73 * sigma * 1 / np.sqrt(0.7 + 0.3*(1+z)**3) * u.Mpc # in Mpc
        r200_asec = (cosmo.arcsec_per_kpc_proper(z) * r200).to(u.arcsec)

    print(f'R200 = {r200} = {r200_asec}')

    # Download the cutout with unagi
    cluster_file = hsc_cutout(coord, cutout_size=r200_asec, filters='r', archive=pdr2,
                                use_saved=True, output_dir='data/cutouts/', verbose=True,
                                save_output=True, mask=True)

    # Find stars
    star_cat = fits.open('data/stars_all.fits')[1].data
    mags = star_cat['G_Gaia']

    # Limiting radius is either from the fit or the full PSF cutout size, whichever is smaller
    rlim = r200_asec.value + np.minimum((0.168 * (15.75*mags**2 - 606.56*mags + 5883.90 + 200)), 2000)

    star_coords = SkyCoord(star_cat['ra'], star_cat['dec'], unit='deg')
    separations = coord.separation(star_coords).arcsec
    close = star_coords[separations < rlim]
    
    print(f'{len(close)} stars to subtract')

    # Order stars to subtract by magnitude
    close_mags = star_cat[separations < rlim]['G_Gaia']
    mag_order = np.argsort(close_mags)
    close = close[mag_order]

    header = cluster_file[1].header
    wcs = WCS(header)
    stars_px = skycoord_to_pixel(close, wcs)

    done_coords = []
    scale_factors = []
    fit_params = {}

    # Set up PDF
    with PdfPages(f'{results_dir}/{sample}_{cluster_id}.pdf') as pdf:
        # Go through each star
        for i,star_coord in enumerate(close):
            print(f'---------- Star {i+1}/{len(close)} ----------')
            mag = close_mags[mag_order[i]]
            star = Star(star_coord)
            if star.file is None:
                continue

            scattered_light = star.subtract_other_stars(done_coords, scale_factors, psf)

            # Display star cutout, scattered light plane, and subtracted cutout
            fig = plt.figure(layout='constrained', figsize=(9,3))
            gs = GridSpec(1, 3, figure=fig)
            ax = fig.add_subplot(gs[0,0])
            ax.imshow(star.original_cutout, norm='asinh', vmin=0, vmax=10)
            ax.set_title(mag)
            ax = fig.add_subplot(gs[0,1])
            ax.imshow(scattered_light, norm='asinh', vmin=0, vmax=10)
            ax = fig.add_subplot(gs[0,2])
            ax.imshow(star.cutout, norm='asinh', vmin=0, vmax=10)
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)

            # Run modelling
            regs = get_regs(star_coord, wcs)
            hsc_mask = star.make_hsc_mask(regs)
            star.make_star_mask(hsc_mask)
            fit_masks = star.mask_star_unmasked.astype(bool) | star.other_stars_mask.astype(bool) | star.hsc_mask
            star.measure_star_profile(fit_masks)
            scale_factor, scale_factor_dist = psf.scale_psf(star)

            fig = plot_star_modelling(cluster_file, star, fit_masks, scale_factor, scale_factor_dist, stars_px, psf)
            done_coords.append(star_coord)
            scale_factors.append(scale_factor)
            fit_params[(star_coord.ra.value, star_coord.dec.value)] = star.fit_params

            if fig is not None:
                pdf.savefig(fig, bbox_inches='tight')
                plt.close(fig)
            
            print(scale_factor)

    done_coords = np.array([[c.ra.value, c.dec.value] for c in done_coords])
    np.save(f'{results_dir}/{sample}_{cluster_id}_done_coords.npy', done_coords)
    np.save(f'{results_dir}/{sample}_{cluster_id}_scale_factors.npy', scale_factors)
    with open(f'{results_dir}/{sample}_{cluster_id}_fit_params.pkl', 'wb') as f:
        pickle.dump(fit_params, f)

if __name__=='__main__':
    if len(sys.argv) > 1:
        sample = sys.argv[1]
        idx = int(sys.argv[2])
        if sample == 'gama':
            table = ascii.read('data/gama_valid_images.tbl')
            cluster_id = table[idx]['GroupID']
            # cluster_id = idx
        else:
            table = ascii.read('data/camira_final.tbl')[:125]
            cluster_id = table[idx]['ID']
            # cluster_id = idx
    else:
        cluster_id = 400221
        sample = 'gama'

    print(sample, cluster_id)
    main(sample, cluster_id)

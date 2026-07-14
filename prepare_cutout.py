from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
import astropy.units as u
from astropy.wcs import WCS
from astropy.wcs.utils import skycoord_to_pixel
import matplotlib.pyplot as plt
import numpy as np
import pickle
from regions import CircleSkyRegion, CirclePixelRegion, PixCoord
import sys

from star_subtraction import subtract_from_cutout, get_regs, Psf, Star
from masking import *
from fit_ellipse import *
from create_profile import *

def mask_radius_coupon(mag):
    # Relation for circular star mask size from Coupon et al. (2018)
    if mag < 9:
        return 708.9 * np.exp(-mag/8.41)
    else:
        return 694.7 * np.exp(-mag/4.04)

def resize_star_masks(subtracted, all_masks, target_hdu, target_coord, done_coords, fit_params, threshold):
    image = subtracted
    header = target_hdu[1].header
    wcs = WCS(header)

    new_star_regs = None
    if len(done_coords) == 0:
        print('No stars to subtract')
        return new_star_regs
    
    # Get all the relevant regs
    all_circles = []
    all_spikes = []
    radius_px = np.sqrt((image.shape[0]/2)**2 + (image.shape[1]/2)**2) + 100
    all_stars_reg, centre_spike, centre_circle = get_regs(target_coord, wcs, as_list=True, radius=radius_px*0.168/60)
    all_stars_compound_reg = None
    for reg in all_stars_reg:
        # Split into circles and spikes
        if isinstance(reg, CircleSkyRegion):
            all_circles.append(reg)
        else:
            all_spikes.append(reg) 
        # and make a CompoundSkyRegion for later
        if all_stars_compound_reg is None:
            all_stars_compound_reg = reg
        else:
            all_stars_compound_reg = all_stars_compound_reg | reg 

    # Make sure all the masks are added
    if len(centre_spike) > 0:
        for spike in centre_spike:
            all_spikes.append(spike)
            all_stars_compound_reg = all_stars_compound_reg | spike
    if len(centre_circle) > 0:
        for circle in centre_circle:
            all_circles.append(circle)
            all_stars_compound_reg = all_stars_compound_reg | circle
    
    # Are there any coords that are not in all_stars_reg? Either coord is not in
    # cutout, or star mask is missing
    done_skycoords = SkyCoord(done_coords, unit='deg')
    in_all_stars = all_stars_compound_reg.contains(done_skycoords, wcs)

    # Which of these are because of missing star masks?
    dist_from_centre = target_coord.separation(done_skycoords)
    dist_from_centre_px = dist_from_centre.arcsec / 0.168
    outside = dist_from_centre_px > radius_px 
    missing = ~in_all_stars & ~outside

    if np.sum(missing) > 0:
        print(f'{np.sum(missing)} star mask(s) missing')

    if np.sum(in_all_stars) == 0:
        print('No star masks in cutout')
        return None

    # Which regs are not being resized?
    all_circles = np.array(all_circles)
    check_coords = SkyCoord(done_coords[in_all_stars], unit='deg')
    centres = SkyCoord([reg.center for reg in all_circles], unit='deg')
    idx, sep, _ = check_coords.match_to_catalog_sky(centres)
    # Remove any matches that are > 1 arcsecond separation
    resize_coords = check_coords[sep < 1 * u.arcsec]
    idx = idx[sep < 1 * u.arcsec]
    to_resize = all_circles[idx]
    not_to_resize_mask = np.ones_like(all_circles, dtype=bool)
    not_to_resize_mask[idx] = 0
    not_to_resize = all_circles[not_to_resize_mask]

    # Put these as is into the output reg file
    for spike in all_spikes:
        spike_mask = spike.to_pixel(wcs).to_mask().to_image(image.shape)
        if spike_mask is not None:
            if new_star_regs is None:
                new_star_regs = spike
            else:
                new_star_regs = new_star_regs | spike
    for circle in not_to_resize:
        circle_mask = circle.to_pixel(wcs).to_mask().to_image(image.shape)
        if circle_mask is not None:
            if new_star_regs is None:
                new_star_regs = circle
            else:
                new_star_regs = new_star_regs | circle

    # Fix the missing star masks
    if np.sum(missing) > 0:
        resize_coords = np.append(resize_coords, done_skycoords[missing])
        star_cat = fits.open('data/stars_all.fits')[1].data
        mags = star_cat['G_Gaia']

        all_star_coords = SkyCoord(star_cat['ra'], star_cat['dec'], unit='deg')
        match_ids, _, _ = done_skycoords[missing].match_to_catalog_sky(all_star_coords)
        mags = mags[match_ids]
        
        for c, mag in zip(done_skycoords[missing], mags):
            # Create a default star mask
            mask_radius = mask_radius_coupon(mag)
            circle = CircleSkyRegion(c, mask_radius*u.arcsec)
            circle.to_pixel(wcs).plot(edgecolor='red')
            to_resize = np.append(to_resize, circle)
        print('Added missing star masks')
    psf = Psf()

    # Measure profile from star coord and find where it becomes negligible
    # Go through each star that needs resizing
    for coord, this_star_circle in zip(resize_coords, to_resize):
        this_star_mask = this_star_circle.to_pixel(wcs).to_mask().to_image(image.shape)

        if this_star_mask is None:
            # No overlap in image of star mask, no need to worry about this
            continue

        star = Star(coord, target_hdu)
        star.cutout = subtracted
        star.fit_params = fit_params

        img_profile = star.measure_star_profile(all_masks)

        max_rad = this_star_circle.radius.to(u.deg).value
        max_rad_pix = ((max_rad*u.deg).to(u.arcsec) / 0.168).value
        star_c, star_r = star.pix_coord

        # At what radius do the residuals become negligible (must be greater than
        # the minimum fit radius)
        fit_r_min = star.fit_params[(coord.ra.value, coord.dec.value)]['r_min']
        res_ok = (np.abs(img_profile) < np.abs(threshold)) & (psf.r > fit_r_min)
        res_ok = res_ok[psf.r <= max_rad_pix] # Truncate to maximum possible radius

        if np.sum(res_ok) == 0:
            # No valid radius
            radius = 0
        else:
            max_rad_idx = np.where(psf.r <= max_rad_pix)[0][-1]
            radius = psf.r[max_rad_idx + 1 - np.argmin(res_ok[::-1])] # This finds where all subsequent residuals are ok

        if radius == 0 or radius > max_rad_pix:
            # Something's weird, just use the original bright star mask 
            new_circle = CirclePixelRegion(PixCoord(star_c, star_r), max_rad_pix)
        else:
            # Create a new circle pixel region for this star
            new_circle = CirclePixelRegion(PixCoord(star_c, star_r), radius)
        if new_star_regs is None:
            new_star_regs = new_circle.to_sky(wcs)
        else:
            new_star_regs = new_star_regs | new_circle.to_sky(wcs)

    return new_star_regs

def prepare_cutout(args, cluster_id, coord, cluster_file, star_model_dir, output_dir):
    wcs = WCS(cluster_file[1].header)

    # Star subtraction
    done_coords = np.load(star_model_dir+f'{args.sample}_{cluster_id}_done_coords.npy')
    done_coords = np.array([SkyCoord(c[0], c[1], unit='deg') for c in done_coords])
    factors = np.load(star_model_dir+f'{args.sample}_{cluster_id}_scale_factors.npy')
    with open(f'{star_model_dir}/{args.sample}_{cluster_id}_fit_params.pkl', 'rb') as f:
        fit_params = pickle.load(f)

    psf = Psf()
    subtracted, scattered_light = subtract_from_cutout(cluster_file, done_coords, factors, psf)
    
    original_cutout = cluster_file[1].data

    mask = cluster_file[2].data.astype(int)
    mask = ((mask & (1 << 9))).astype(bool)

    hsc_mask = np.array(cluster_file[2].data).astype(int)
    # Check that there are no no-data areas in the cutout -> these tend to be messed up since they are right at the edge of the observed area
    frac_no_data = np.sum((hsc_mask & (1 << 8)).astype(bool)) / np.sum(np.ones_like(hsc_mask))
    if frac_no_data > 0.15:
        print('ERROR: >15% of image has no data, likely bad data.')
        plt.subplot(121)
        plt.imshow(cluster_file[1].data, norm='asinh', vmin=0, vmax=10)
        plt.subplot(122)
        plt.imshow(hsc_mask & (1 << 8), interpolation='none', cmap='gray')
        plt.savefig(f'{output_dir}/error.png')
        sys.exit(1)
    # mask = ((mask & (1 << 0)) | (mask & (1 << 3)) | (mask & (1 << 8)) | (mask & (1 << 9))).astype(bool)
    hsc_mask = ((hsc_mask & (1 << 0)) | (hsc_mask & (1 << 8))).astype(bool)

    # Get star masks from the .reg file
    radius_px = np.sqrt((original_cutout.shape[0]/2)**2 + (original_cutout.shape[1]/2)**2) + 100
    stars_reg, centre_spike, centre_circle = get_regs(coord, wcs, radius=radius_px*0.168/60)
    if centre_spike is not None:
        stars_reg = stars_reg | centre_spike
    if centre_circle is not None:
        stars_reg = stars_reg | centre_circle

    if stars_reg is None:
        stars_mask = np.zeros_like(original_cutout, dtype=bool)
    else:  
        stars_mask = stars_reg.to_pixel(wcs).to_mask().to_image(original_cutout.shape)
        if stars_mask is not None:
            stars_mask = stars_mask.astype(bool)
        else:
            stars_mask = np.zeros_like(original_cutout, dtype=bool)

    mask = hsc_mask# | stars_mask

    print('First pass masking...')
    mask_unmasked, combined_mask, mask_central_patch, _ = make_masks(subtracted, mask, output_dir, save_output=False)

    # Combine all masks
    all_masked = np.ma.array(subtracted, mask=(combined_mask | mask | mask_central_patch))
    all_masks = (combined_mask | mask | mask_central_patch)

    print('Resizing the bright star masks...')
    # Resize the star masks
    mean, median, rms = sigma_clipped_stats(original_cutout, mask=(all_masks | stars_mask))
    print(mean, median, rms)
    new_star_regs = resize_star_masks(subtracted, all_masks, cluster_file, coord, done_coords, fit_params, 3*median)
    print('Star masks resized')
    if new_star_regs is not None:
        new_star_mask = new_star_regs.to_pixel(wcs).to_mask().to_image(original_cutout.shape).astype(bool)
    else:
        new_star_mask = stars_mask
    np.save(f'{output_dir}/new_star_masks.npy', new_star_mask)

    centre = skycoord_to_pixel(coord, wcs)

    if new_star_mask[int(centre[1]), int(centre[0])] == 1:
        print('ERROR: Cluster centre falls under a bright star mask. Check the masks.')
        plt.imshow(np.ma.array(original_cutout, mask=new_star_mask), norm='asinh', vmin=0, vmax=10)
        plt.savefig(f'{output_dir}/error.png')
        plt.close()
        sys.exit(1)

    # Remake all_masks with new star mask
    new_mask = hsc_mask | new_star_mask
    all_masked = np.ma.array(subtracted, mask=(combined_mask | new_mask | mask_central_patch))

    # Display the result of the star subtraction
    plt.figure(figsize=(18,12))
    plt.subplot(231)
    plt.imshow(original_cutout, norm='asinh', vmin=0, vmax=10)
    plt.subplot(232)
    plt.imshow(scattered_light, norm='asinh', vmin=0, vmax=10)
    plt.subplot(233)
    plt.imshow(subtracted, norm='asinh', vmin=0, vmax=10)
    plt.subplot(234)
    plt.imshow(original_cutout * ~new_mask, norm='asinh', cmap='seismic', interpolation='none', vmin=-0.5, vmax=0.5)
    plt.subplot(235)
    plt.imshow(subtracted * ~new_mask, norm='asinh', cmap='seismic', interpolation='none', vmin=-0.5, vmax=0.5)
    plt.subplot(236)
    maxval = np.max(np.abs(all_masked))
    plt.imshow(all_masked, norm='asinh', cmap='seismic', interpolation='none', vmin=-maxval, vmax=maxval)
    cbar = plt.colorbar(ticks=np.round(np.linspace(-maxval, maxval, 7), 2))
    cbar.ax.set_yticklabels(np.round(np.linspace(-maxval, maxval, 7), 2))
    plt.savefig(f'{output_dir}/1_starsubtracted.png', bbox_inches='tight')
    plt.close()

    unmasked_all_masks = mask_unmasked | new_mask
    all_masks = all_masks | new_mask

    return subtracted, all_masks, unmasked_all_masks

def subtract_const_background(original_cutout, subtracted, all_masks, mask_unmasked, output_dir, pixcoord):
    isophotes_final, final_isophotes_tbl = fit_ellipse(subtracted, mask_unmasked, None, None, pixcoord, save_output=False)

    subtracted_profile = create_profile(subtracted, all_masks, final_isophotes_tbl, None, save_output=False)
    original_profile = create_profile(original_cutout, all_masks, final_isophotes_tbl, None, save_output=False)
    
    indices = np.arange(len(final_isophotes_tbl), dtype=int)
    ellipse_centre = final_isophotes_tbl['x0'][0], final_isophotes_tbl['y0'][0]
    plt.figure(figsize=(10,10))
    plt.imshow(np.where(all_masks, np.nan, subtracted), norm='asinh', vmin=0, vmax=1, interpolation='none')
    for i,iso in enumerate(isophotes_final):
        if final_isophotes_tbl[i]['stop_code'] == 4:
            color = 'w'
        else:
            color = 'r'
        ap = EllipticalAperture(ellipse_centre, iso.sma, iso.sma*(1-iso.eps), iso.pa)
        # plt.plot(*iso.sampled_coordinates(), color=color, linewidth=0.7)
        ap.plot(facecolor='none', edgecolor=color, linewidth=0.7)
    plt.savefig(f'{output_dir}/2_skysubtraction.png', bbox_inches='tight')
    plt.close()

    r = original_profile['smas (pix)']

    grads = np.gradient(subtracted_profile['counts'])
    not_nan_r = r[~np.isnan(subtracted_profile['counts'])]
    not_nan_prof = subtracted_profile['counts'][~np.isnan(subtracted_profile['counts'])]

    if np.all(grads[~np.isnan(grads)] < 0):
        background = subtracted_profile['counts'][-1] # Strictly decreasing profile, just use outer point
        np.save(f'{output_dir}/constant_background_points.npy', np.array([r[-1], background]))
        boundary_min_grad = -1
        included_points = background
    else:
        # Linear regression - find where the profile becomes the most flat
        gradients = []
        
        for i in range(-len(not_nan_prof), -1):
            fit = np.polyfit(not_nan_r[i:], not_nan_prof[i:], deg=1)
            gradients.append(fit[0])

        min_grad = np.argmin(np.abs(gradients))

        boundary_min_grad = list(range(-len(not_nan_prof), -1))[min_grad]
        included_points = not_nan_prof[boundary_min_grad:]
        np.save(f'{output_dir}/constant_background_points.npy', np.array([not_nan_r[boundary_min_grad:], included_points]))
        # background = np.median(included_points)
        background = not_nan_prof[-1]

    plt.plot(r, original_profile['counts'], '-o', markersize=4, label='Original')
    plt.plot(r, subtracted_profile['counts'], '-o', markersize=4, label='PSF subtracted')
    plt.axhline(0, color='k', lw=0.8)
    plt.axvline(not_nan_r[boundary_min_grad], ls='dashed', color='gray', label='Radius boundary')
    plt.axhline(background, ls='dashed', color='C3', label='correction: '+str(background))
    plt.ylabel('Counts')
    plt.xlabel('Radius/SMA [pix]')
    plt.ylim(-0.01, 0.04)
    plt.legend()
    plt.savefig(f'{output_dir}/3_constantskyvalue.png', bbox_inches='tight')
    plt.close()

    print(f'Subtracting {background} from cutout...')
    print(f'Background uncertainty = {np.std(included_points)}')

    subtracted = subtracted - background

    return subtracted

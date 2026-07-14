import matplotlib.pyplot as plt
import numpy as np
from photutils.aperture import EllipticalAperture
from photutils.isophote import EllipseGeometry, Ellipse, EllipseSample, IsophoteList, Isophote
import sys

def fit_ellipse(subtracted, all_masks, mask_central_patch, output_dir, pixel_coord, save_output=True):
    masked = np.ma.array(subtracted * 10000, mask=all_masks)
    masked_real = np.ma.array(subtracted, mask=all_masks)
    # centre = SkyCoord(ra, dec, unit='deg')
    # centre = skycoord_to_pixel(coord, wcs)
    centre = pixel_coord

    sma_trials = [10, 5, 2]
    success = 0
    for i, sma_trial in enumerate(sma_trials):
        # First try to fit with defaults. If it doesn't work, usually this is because the initial sma guess is too big.
        geo = EllipseGeometry(x0=centre[0], y0=centre[1], sma=sma_trial,
                                eps=0.2, 
                                pa=90/180*np.pi)
        ellipse = Ellipse(masked, geometry=geo)
        # Initial fit - no fixed centre, lower tolerance on masked data
        isophotes = ellipse.fit_image(step=0.2, integrmode='median', minsma=5, fflag=0.5)
        print(f'{len(isophotes)} fit on initial attempt')
        iso_table = isophotes.to_table()
        print(iso_table)
        if len(iso_table) > 0:
            success = 1
            break

    if not success:
        print('Could not fit any ellipses with default initial guesses. Need to manually determine sane initial guesses.')
        sys.exit(1)

    if save_output:
        coords = np.where(mask_central_patch)
        xmin, xmax = np.min(coords[0]), np.max(coords[0])
        ymin, ymax = np.min(coords[1]), np.max(coords[1])
        maxsize = np.max([xmax-xmin, ymax-ymin])
        centre = subtracted.shape[0]/2, subtracted.shape[1]/2

        plt.figure(figsize=(20,10))
        plt.subplot(121)
        plt.imshow(subtracted * ~all_masks, norm='asinh', vmin=0, vmax=10, interpolation='none')
        for iso in isophotes:
            ap = EllipticalAperture((iso.x0, iso.y0), iso.sma, iso.sma*(1-iso.eps), iso.pa)
            ap.plot(facecolor='none', edgecolor='w', linewidth=0.7)
            # plt.plot(*iso.sampled_coordinates(), color='white', linewidth=0.5)
        plt.xlim(centre[1]-maxsize, centre[1]+maxsize)
        plt.ylim(centre[0]+maxsize, centre[0]-maxsize)
        plt.subplot(122)
        plt.imshow(subtracted * ~all_masks, norm='asinh', vmin=0, vmax=10, interpolation='none')
        for iso in isophotes:
            ap = EllipticalAperture((iso.x0, iso.y0), iso.sma, iso.sma*(1-iso.eps), iso.pa)
            ap.plot(facecolor='none', edgecolor='w', linewidth=0.7)
            # plt.plot(*iso.sampled_coordinates(), color='white', linewidth=0.5)
        plt.savefig(f'{output_dir}/8_initialisophotes.png', bbox_inches='tight')
        plt.close()

    print(f'Fitting ellipse with fixed centre...')
    last_good_ellipse = iso_table[(iso_table['stop_code'] == 0) | (iso_table['stop_code'] == 2)][-1]
    ellipse_centre = np.nanmedian(iso_table['x0'][:len(iso_table)]), np.nanmedian(iso_table['y0'][:len(iso_table)])

    geo = EllipseGeometry(x0=ellipse_centre[0], y0=ellipse_centre[1], sma=last_good_ellipse['sma'],
                        eps=last_good_ellipse['ellipticity'], 
                        pa=last_good_ellipse['pa'].value/180*np.pi,
                        fix_center=True)
    ellipse = Ellipse(masked, geometry=geo, threshold=10000)

    sma = 2
    step = 0.2
    maxsma = subtracted.shape[0]//2
    isophotes_fixed_cen = []
    while sma < maxsma:
        if sma < geo.sma:
            going_inwards = True
        else:
            going_inwards = False
        isophote = ellipse.fit_isophote(sma=sma, step=step, fflag=0.3, integrmode='median', 
                            minit=10, maxit=50, isophote_list=isophotes_fixed_cen, going_inwards=going_inwards)

        if isophote.stop_code != 0 or isophote.grad_r_error is None or isophote.grad_r_error > 0.35:
            # Failed to fit isophote, use previous parameters
            isophotes_fixed_cen.pop()
            isophote = ellipse.fit_isophote(sma=sma, step=step, fflag=0.3, integrmode='median', 
                                            minit=10, maxit=50, isophote_list=isophotes_fixed_cen, 
                                            noniterate=True, going_inwards=going_inwards)
        sma *= 1+step
    
    isophotes_fixed_cen = IsophoteList(isophotes_fixed_cen)

    isophotes_tbl = isophotes_fixed_cen.to_table('all')

    # Find unfitted ellipses between fitted ellipses
    indices = np.arange(len(isophotes_tbl), dtype=int)
    idx_fitted = indices[isophotes_tbl['stop_code'] == 0]
    isophotes_final = IsophoteList([isophotes_fixed_cen[i] for i in idx_fitted])
    idx_unfitted = indices[isophotes_tbl['stop_code'] != 0]
    idx_first_fitted = idx_fitted[0]
    idx_last_fitted = idx_fitted[-1]

    for i in idx_unfitted:
        if i < idx_first_fitted:
            # If before first fitted ellipse, use same geometry as first fitted ellipse
            this_iso = isophotes_fixed_cen[i]
            first_iso = isophotes_fixed_cen[idx_first_fitted]
            new_sample = EllipseSample(image=masked, sma=this_iso.sma, x0=this_iso.x0, y0=this_iso.y0, eps=first_iso.eps, position_angle=first_iso.pa)
            new_sample.update()
            new_iso = Isophote(new_sample, niter=0, valid=True, stop_code=4)
            isophotes_final.append(new_iso)
            continue
        elif i > idx_last_fitted:
            # Leave as is if after last fitted ellipse
            isophotes_final.append(isophotes_fixed_cen[i])
            continue

        # Find nearest fitted
        prev_fit_idx = idx_fitted[idx_fitted < i][-1]
        next_fit_idx = idx_fitted[idx_fitted > i][0]
        prev_fit = isophotes_fixed_cen[prev_fit_idx]
        next_fit = isophotes_fixed_cen[next_fit_idx]

        # Interpolate between these ellipses for current ellipse
        old_iso = isophotes_fixed_cen[i]
        perc_step = (old_iso.sma - prev_fit.sma) / (next_fit.sma - prev_fit.sma)
        new_eps = prev_fit.eps + (next_fit.eps - prev_fit.eps) * perc_step 
        new_pa_step = (((next_fit.pa - prev_fit.pa + np.pi/2) % np.pi) - np.pi/2) * perc_step
        new_pa = prev_fit.pa + new_pa_step

        new_sample = EllipseSample(image=masked, sma=old_iso.sma, x0=old_iso.x0, y0=old_iso.y0, eps=new_eps, position_angle=new_pa)
        new_sample.update()
        new_iso = Isophote(new_sample, niter=0, valid=True, stop_code=4)

        isophotes_final.append(new_iso)
    
    isophotes_final.sort() # reorder by sma

    final_isophotes_tbl = isophotes_final.to_table('all')
    print(final_isophotes_tbl)
    plt.close()

    if save_output:
        plt.figure(figsize=(20,10))
        plt.subplot(121)
        plt.imshow(masked_real, norm='asinh', vmin=0, vmax=1, interpolation='none', cmap='viridis')
        for i,iso in enumerate(isophotes_final):
            if final_isophotes_tbl[i]['stop_code'] == 4:
                color = 'w'
            else:
                color = 'r'
            ap = EllipticalAperture(ellipse_centre, iso.sma, iso.sma*(1-iso.eps), iso.pa)
            # plt.plot(*iso.sampled_coordinates(), color=color, linewidth=0.7)
            ap.plot(facecolor='none', edgecolor=color, linewidth=0.7)
        plt.xlim(centre[1]-maxsize, centre[1]+maxsize)
        plt.ylim(centre[0]+maxsize, centre[0]-maxsize)
        plt.subplot(122)
        plt.imshow(masked_real, norm='asinh', vmin=0, vmax=1, interpolation='none', cmap='viridis')
        for i,iso in enumerate(isophotes_final):
            if final_isophotes_tbl[i]['stop_code'] == 4:
                color = 'w'
            else:
                color = 'r'
            ap = EllipticalAperture(ellipse_centre, iso.sma, iso.sma*(1-iso.eps), iso.pa)
            ap.plot(facecolor='none', edgecolor=color, linewidth=0.7)
            # plt.plot(*iso.sampled_coordinates(), color=color, linewidth=0.7)
        plt.savefig(f'{output_dir}/9_ellipses.png', bbox_inches='tight')
        plt.close()

    return isophotes_final, final_isophotes_tbl
    # return isophotes_fixed_cen, final_isophotes_tbl

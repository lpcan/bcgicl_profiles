import argparse
from astropy.coordinates import SkyCoord
from astropy.cosmology import FlatLambdaCDM
from astropy.io import ascii
import astropy.units as u
from astropy.wcs import WCS 
from astropy.wcs.utils import skycoord_to_pixel
import numpy as np
import os
import pickle
import sys
from unagi import hsc 
from unagi.task import hsc_cutout

from prepare_cutout import prepare_cutout, subtract_const_background
from masking import make_masks
from fit_ellipse import fit_ellipse
from create_profile import create_profile, plot_profile

parser = argparse.ArgumentParser()
parser.add_argument('sample')
parser.add_argument('idx', type=int)
parser.add_argument('-r', '--rerun', action='store_true')
parser.add_argument('-m', '--masking', action='store_true')
parser.add_argument('-e', '--ellipse', action='store_true')

if __name__=='__main__':
    args = parser.parse_args()

    cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
    pdr2 = hsc.Hsc(dr='pdr2', rerun='pdr2_dud')
    cutouts_dir = 'data/cutouts/'
    star_model_dir = 'data/star_modelling_results/'
    output_dir = f'results/{args.sample}/'

    if args.sample == 'camira':
        table = ascii.read('data/camira_sample.tbl')
        cluster_id = table[args.idx]['ID']

        # cluster_id = idx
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
        cluster = table[table['ID'] == cluster_id][0]
        ra, dec = cluster['RA [deg]'], cluster['Dec [deg]']
        coord = SkyCoord(ra, dec, unit='deg')
        z = cluster['BCG redshift'] if cluster['BCG redshift'] != -1 else cluster['z_cl']

        m200 = 3e14 * np.exp(1/0.83 * (np.log(cluster['Richness']) - 3.36 + 0.2 * np.log((1+z)/1.6) - 3.5 * np.log((1+z)/1.6)**2)) / 0.7 # Msun - Viola 2015
        sigma = np.cbrt(1/(1.2e15) * np.sqrt(0.7 + 0.3*(1+z)**3) * m200) # in 1000kms-1 - Oliva-Altamirano 2017
        r200 = 1.73 * sigma * 1 / np.sqrt(0.7 + 0.3*(1+z)**3) * u.Mpc # in Mpc - Oliva-Altamirano 2017

        r200_asec = (r200 * cosmo.arcsec_per_kpc_proper(z)).to(u.arcsec)

    if args.sample == 'gama':
        table = ascii.read('data/gama_sample.tbl')
        if args.idx > 87:
            cluster_id = args.idx
        else:
            cluster_id = table[args.idx]['GroupID']
        cluster = table[table['GroupID'] == cluster_id][0]
        ra, dec = cluster['IterCenRA'], cluster['IterCenDec']
        coord = SkyCoord(ra, dec, unit='deg')
        z = cluster['IterCenZ']
        sigma = cluster['VelDisp'] / 1000 # in 100 km s-1
        r200 = 1.73 * sigma * 1 / np.sqrt(0.7 + 0.3*(1+z)**3) * u.Mpc # in Mpc
        r200_asec = (cosmo.arcsec_per_kpc_proper(z) * r200).to(u.arcsec)

    output_dir += f'{cluster_id}'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    masking = args.rerun or args.masking
    ellipse = args.rerun or args.masking or args.ellipse

    ################ Prepare cutout #####################
    print(f'{args.sample} {cluster_id}')
    print(f'Coords: {coord}, size: {r200_asec}')

    if not os.path.exists(f'{output_dir}/subtracted.npy') or args.rerun:
        print('###### Preparing the cutout ######')
        cluster_file = hsc_cutout(coord, cutout_size=r200_asec, filters='r', archive=pdr2, 
                            use_saved=True, output_dir=cutouts_dir, verbose=True, 
                            save_output=True, mask=True)

        subtracted, all_masks, unmasked_all_masks = prepare_cutout(args, cluster_id, coord, cluster_file, star_model_dir, output_dir)
        print('--- Star subtraction and masking done ---')

        print('Measuring background profiles...')
        wcs = WCS(cluster_file[1].header)
        pixcoord = skycoord_to_pixel(coord, wcs)
        subtracted = subtract_const_background(cluster_file[1].data, subtracted, all_masks, unmasked_all_masks, output_dir, pixcoord)

        np.save(f'{output_dir}/subtracted.npy', subtracted)

    else:
        print('###### Loading prepared cutout ######')
        cluster_file = hsc_cutout(coord, cutout_size=r200_asec, filters='r', archive=pdr2, 
                            use_saved=True, output_dir=cutouts_dir, verbose=True, 
                            save_output=True, mask=True)
        subtracted = np.load(f'{output_dir}/subtracted.npy')
    # Save the subtracted cutout?
    print('--- Cutout preparation done ---')

    ################ Mask the cutout #####################
    hsc_mask = np.array(cluster_file[2].data).astype(int)
    hsc_mask = ((hsc_mask & (1 << 0)) | (hsc_mask & (1 << 8))).astype(bool)
    stars_mask = np.load(f'{output_dir}/new_star_masks.npy')
    image_mask = hsc_mask | stars_mask
    
    if not os.path.exists(f'{output_dir}/mask_unmasked.npy') or masking:
        print('###### Masking ######')
        mask_unmasked, combined_mask, mask_central_patch, shredded_flag = make_masks(subtracted, image_mask, output_dir)

        if shredded_flag:
            mask_unmasked_unshredded = np.load(f'{output_dir}/mask_unmasked_unshredded.npy')

        np.save(f'{output_dir}/mask_unmasked.npy', mask_unmasked)
        np.save(f'{output_dir}/combined_mask.npy', combined_mask)
        np.save(f'{output_dir}/mask_central_patch.npy', mask_central_patch)
    else:
        print('###### Loading prepared masks #####')
        mask_unmasked = np.load(f'{output_dir}/mask_unmasked.npy')
        combined_mask = np.load(f'{output_dir}/combined_mask.npy')
        mask_central_patch = np.load(f'{output_dir}/mask_central_patch.npy')

        if os.path.exists(f'{output_dir}/mask_unmasked_unshredded.npy'):
            shredded_flag = 1
            # Determined to be a shredded galaxy
            mask_unmasked_unshredded = np.load(f'{output_dir}/mask_unmasked_unshredded.npy')
        else:
            shredded_flag = 0

    print('--- Masking done ---')

    ################# Ellipse fitting #####################
    all_masks = (mask_unmasked | image_mask)
    if shredded_flag:
        all_masks_unshredded = (mask_unmasked_unshredded | image_mask)

    if not os.path.exists(f'{output_dir}/isophotes_table.tbl') or ellipse:
        print('###### Ellipse fitting ######')
        wcs = WCS(cluster_file[1].header)
        pixel_coord = skycoord_to_pixel(coord, wcs)
        isophotes_final, final_isophotes_tbl = fit_ellipse(subtracted, all_masks, mask_central_patch, output_dir, pixel_coord)

        with open(f'{output_dir}/isophotes_final.pkl', 'wb') as f:
            pickle.dump(isophotes_final, f)
        final_isophotes_tbl.write(f'{output_dir}/isophotes_table.tbl', format='ascii.fixed_width', overwrite=True)
    else:
        print('###### Loading prepared isophotes ######')
        with open(f'{output_dir}/isophotes_final.pkl', 'rb') as f:
            isophotes_final = pickle.load(f)
    
    final_isophotes_tbl = ascii.read(f'{output_dir}/isophotes_table.tbl', format='fixed_width')
    
    print('--- Ellipse fitting done ---')

    ############### Surface brightness profile #############
    print('###### Measuring SB profile ######')
    if shredded_flag:
        shredded_prof = create_profile(subtracted, all_masks, final_isophotes_tbl, output_dir, save_output=False)
        unshredded_prof = create_profile(subtracted, all_masks_unshredded, final_isophotes_tbl, output_dir)
        plot_profile(unshredded_prof, output_dir, z, alt_prof=shredded_prof)
    else:
        prof = create_profile(subtracted, all_masks, final_isophotes_tbl, output_dir)
        plot_profile(prof, output_dir, z)

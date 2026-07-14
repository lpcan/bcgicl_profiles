from astropy.convolution import Gaussian2DKernel, convolve
from photutils.background import Background2D
from photutils.segmentation import detect_threshold, detect_sources, deblend_sources
import matplotlib.pyplot as plt
import numpy as np

def make_cold_mask(subtracted, convolved, mask, output_dir, save_output=True):
    print('Cold masking...')

    # threshold = detect_threshold(subtracted, mask=mask, nsigma=1.1)
    box_size = subtracted.shape[0]//10
    background = Background2D(subtracted, box_size=box_size, mask=mask)
    segm = detect_sources(convolved, threshold=background.background+background.background_rms*1.1, mask=mask, npixels=40)
    # segm = detect_sources(convolved, threshold, mask=mask, npixels=40)
    deblended = deblend_sources(convolved, segm, npixels=40)#, contrast=0.01)

    centre = subtracted.shape[0]//2, subtracted.shape[1]//2

    if save_output:
        plt.figure(figsize=(12,4))
        plt.subplot(131) 
        plt.imshow(convolved * ~mask, norm='asinh', vmin=0, vmax=10)
        plt.subplot(132)
        plt.imshow(deblended.data, cmap=deblended.cmap, interpolation='none')
        plt.subplot(133)
        plt.imshow(subtracted * ~mask, norm='asinh', vmin=0, vmax=10)
        deblended.plot_patches(facecolor='none')
        plt.xlim(centre[1]-500, centre[1]+500)
        plt.ylim(centre[0]+500, centre[0]-500)
        plt.savefig(f'{output_dir}/4_initialcoldmasking.png', bbox_inches='tight')
        plt.close()

    # Better extract the galaxies in the BCG envelope
    central_label = segm.data[segm.data.shape[0]//2, segm.data.shape[1]//2]
    mask_unmask_central_patch = (segm.data != central_label)
    mask_central_patch = (segm.data == central_label)
    coords = np.where(mask_central_patch)
    xmin, xmax = np.min(coords[0]), np.max(coords[0])
    ymin, ymax = np.min(coords[1]), np.max(coords[1])
    maxsize = np.max([xmax-xmin, ymax-ymin])
    centre_box = subtracted[centre[0]-maxsize:centre[0]+maxsize, centre[1]-maxsize:centre[1]+maxsize]

    threshold_central = detect_threshold(subtracted, mask=mask_unmask_central_patch, nsigma=1.1)
    # Choose the amount of convolution for the segmentation and deblending based on how big the central patch is
    if np.sum(mask_central_patch) > 50000:
        # Very large BCG, large kernel to prevent shredding
        kernel = Gaussian2DKernel(9)
    elif np.sum(mask_central_patch) < 6000:
        # Very small BCG, small kernel to deblend properly
        kernel = Gaussian2DKernel(3)
    else:
        kernel = Gaussian2DKernel(5)
    kernel.normalize()
    convolved_centre_box = convolve(centre_box, kernel) # Just convolve the relevant area to save time
    convolved_central = np.zeros_like(subtracted)# Place it back so that it's the right shape
    convolved_central[centre[0]-maxsize:centre[0]+maxsize, centre[1]-maxsize:centre[1]+maxsize] = convolved_centre_box
    central_sources = detect_sources(convolved_central, threshold_central, mask=mask_unmask_central_patch, npixels=40)

    if central_sources is None:
        # Failed to find any sources, default back to original segmentation
        print('WARNING: Failed to do central remasking, defaulting to original masking.')
        source_labels = deblended.data
        central_deblended = deblended
        noncentral_deblended = deblended
    else:
        # Find the new BCG label
        central_label = central_sources.data[central_sources.data.shape[0]//2, central_sources.data.shape[1]//2]

        # Identify any initial cold labels that overlap with the new BCG label - these should be replaced with our remasked labels
        bcg_mask = central_sources == central_label 
        to_remove = np.unique(deblended.data[bcg_mask]) # Overlaps with the BCG
        to_remove_mask = np.isin(deblended.data, to_remove)
        central_to_keep = central_sources.data[to_remove_mask]
        central_to_keep = central_to_keep[central_to_keep != 0] # Remove any background
        central_sources.keep_labels(central_to_keep)

        noncentral_deblended = deblended
        noncentral_deblended.remove_labels(to_remove)

        # Deblend the central patch
        central_deblended = deblend_sources(convolved_central, central_sources, npixels=40, mode='linear')

        # Combine the noncentral initial sources with remasked central patch
        source_labels = central_deblended.data + np.where(noncentral_deblended.data, np.max(central_deblended.data)+noncentral_deblended.data,0)

    if save_output:
        plt.figure(figsize=(12,6))
        plt.subplot(121)
        plt.imshow(subtracted * ~mask, norm='asinh', vmin=0, vmax=10)
        central_deblended.plot_patches(facecolor='none')
        noncentral_deblended.plot_patches(facecolor='none')
        plt.xlim(centre[1]-maxsize, centre[1]+maxsize)
        plt.ylim(centre[0]+maxsize, centre[0]-maxsize)
        plt.subplot(122)
        plt.imshow(source_labels, cmap=deblended.cmap, interpolation='none')
        plt.savefig(f'{output_dir}/5_remaskedcoldmask.png', bbox_inches='tight')
        plt.close()

    # Unmask the BCG
    central_label = source_labels[source_labels.shape[0]//2, source_labels.shape[1]//2]
    unmasked_labels = source_labels.copy()
    unmasked_labels = np.where(unmasked_labels == central_label, 0, unmasked_labels)

    # Convolve and expand the cold mask
    cold_mask = source_labels
    kernel = Gaussian2DKernel(2)
    unmasked_conv = convolve(unmasked_labels, kernel)
    unmasked_conv[source_labels == central_label] = 0 # Make sure the BCG segment is not covered up

    return cold_mask, unmasked_conv, mask_central_patch

def make_hot_mask(subtracted, unsharp, cold_mask, image_mask, mask_central_patch, output_dir, save_output=True):
    shredded_flag = 0
    print('Hot masking...')
    cold_mask_input = (cold_mask != 0)
    central_label = cold_mask[cold_mask.shape[0]//2, cold_mask.shape[1]//2]
    unmasked_cold_labels = np.where(cold_mask != central_label, cold_mask, 0) 
    unmasked_cold_mask = (unmasked_cold_labels != 0)
    unmask_central_patch = ~mask_central_patch

    # Create the hot mask
    box_size = unsharp.shape[0]//10
    hot_background = Background2D(unsharp, box_size=box_size, mask=(cold_mask_input | image_mask))
    hot_segm = detect_sources(unsharp, threshold=(hot_background.background+hot_background.background_rms*1.2), npixels=7, mask=(cold_mask_input | image_mask))
    hot_deblended = deblend_sources(unsharp, hot_segm, npixels=7)

    # Better extract the galaxies in the BCG envelope
    if np.sum(mask_central_patch) < 6000:
        # Small BCG, relax npixels constraint to avoid missing things that actually matter when the BCG is so small
        hot_background = Background2D(subtracted, box_size=5, mask=unmask_central_patch | image_mask)
        central_sources = detect_sources(unsharp, threshold=hot_background.background_rms*1.2, mask=unmask_central_patch | image_mask, npixels=7, connectivity=4)
    else:
        hot_background = Background2D(subtracted, box_size=7, mask=unmask_central_patch | image_mask)
        central_sources = detect_sources(unsharp, threshold=hot_background.background_rms*1.2, mask=unmask_central_patch | image_mask, npixels=20, connectivity=4)
    
    if np.sum(mask_central_patch) < 6000:
        central_sources = deblend_sources(unsharp, central_sources, npixels=7, connectivity=4)
    else:
        central_sources = deblend_sources(unsharp, central_sources, npixels=20, connectivity=4)

    to_remove = np.unique(hot_deblended.data[~unmask_central_patch | unmasked_cold_mask]) # extract all deblended labels corresponding to central patch
    to_remove = to_remove[to_remove != 0]
    hot_deblended.remove_labels(to_remove)

    # How many new central hot sources do we have?
    num_central_hot = len(np.unique(central_sources.data[~unmasked_cold_mask])) - 1 # Not counting background
    if num_central_hot > 20:
        print('Many identified central hot sources, check the masking. Continuing...')

    # How much of the BCG is now masked?
    num_masked = np.sum(central_sources.data[cold_mask == central_label] > 0)
    fraction_masked = num_masked / np.sum(cold_mask == central_label)
    if fraction_masked > 0.1:
        print(f'>10% of BCG is hot masked ({np.round(fraction_masked*100,2)}%), likely to be a shredded galaxy.')
        shredded_flag = 1

    # Combine the hot_deblended with new masking in the central patch
    hot_sources = hot_deblended.data + np.where(central_sources.data, central_sources.data + np.max(hot_deblended.data), 0)

    central_label = hot_sources[hot_sources.shape[0]//2, hot_sources.shape[1]//2]
    hot_sources = np.where(hot_sources == central_label, 0, hot_sources)

    centre = subtracted.shape[0]//2, subtracted.shape[1]//2
    coords = np.where(mask_central_patch)
    xmin, xmax = np.min(coords[0]), np.max(coords[0])
    ymin, ymax = np.min(coords[1]), np.max(coords[1])
    maxsize = np.max([xmax-xmin, ymax-ymin])
    if save_output:
        convolved = subtracted - unsharp
        plt.figure(figsize=(15,4))
        plt.subplot(131)
        plt.imshow(convolved, norm='asinh')
        plt.xlim(centre[1]-maxsize, centre[1]+maxsize)
        plt.ylim(centre[0]+maxsize, centre[0]-maxsize)
        plt.colorbar()
        plt.subplot(132)
        sub_masked = np.where(unmask_central_patch | image_mask, np.nan, subtracted)
        plt.imshow((sub_masked - convolved) / hot_background.background_rms, vmin=-10, vmax=10, cmap='plasma', interpolation='none')
        plt.xlim(centre[1]-maxsize, centre[1]+maxsize)
        plt.ylim(centre[0]+maxsize, centre[0]-maxsize)
        plt.colorbar()
        plt.subplot(133)
        plt.imshow(np.where(image_mask | unmasked_cold_mask, np.nan, subtracted), norm='asinh', vmin=0, vmax=10)
        central_sources.plot_patches(facecolor='none')
        hot_deblended.plot_patches(facecolor='none')
        plt.xlim(centre[1]-maxsize, centre[1]+maxsize)
        plt.ylim(centre[0]+maxsize, centre[0]-maxsize)
        plt.savefig(f'{output_dir}/6_hotmasking.png', bbox_inches='tight')
        plt.close()

    return hot_sources, shredded_flag

def make_masks(subtracted, image_mask, output_dir, save_output=True):
    kernel = Gaussian2DKernel(5)
    kernel.normalize()
    convolved = convolve(subtracted, kernel)
    cold_mask, unmasked_conv, mask_central_patch = make_cold_mask(subtracted, convolved, image_mask, output_dir, save_output=save_output)

    unsharp = subtracted - convolved
    hot_mask, shredded_flag = make_hot_mask(subtracted, unsharp, cold_mask, image_mask, mask_central_patch, output_dir, save_output=save_output)
    if shredded_flag:
        # Remove the hot masks over the central patch
        hot_mask_nocentral = np.where(mask_central_patch, 0, hot_mask)

    # Expand and combine the masks
    kernel = Gaussian2DKernel(2)
    cold_mask_conv = convolve(cold_mask, kernel)
    kernel = Gaussian2DKernel(1, x_size=3, y_size=3)
    hot_mask_conv = convolve(hot_mask, kernel)
    if shredded_flag:
        hot_mask_conv_nocentral = convolve(hot_mask_nocentral, kernel)

    # Create final combined mask
    mask_unmasked = (unmasked_conv + hot_mask_conv) != 0
    combined_mask = (cold_mask_conv + hot_mask_conv) != 0
    if shredded_flag:
        mask_unmasked_nocentral = (unmasked_conv + hot_mask_conv_nocentral) != 0
        np.save(f'{output_dir}/mask_unmasked_unshredded.npy', mask_unmasked_nocentral)

    centre = subtracted.shape[0]//2, subtracted.shape[1]//2
    coords = np.where(mask_central_patch)
    xmin, xmax = np.min(coords[0]), np.max(coords[0])
    ymin, ymax = np.min(coords[1]), np.max(coords[1])
    maxsize = np.max([xmax-xmin, ymax-ymin])

    if save_output:
        plt.figure(figsize=(12,6))
        plt.subplot(121)
        plt.imshow(subtracted * ~mask_unmasked * ~image_mask, norm='asinh', vmin=0, vmax=10, interpolation='none')
        coords = np.where(mask_central_patch)
        xmin, xmax = np.min(coords[0]), np.max(coords[0])
        ymin, ymax = np.min(coords[1]), np.max(coords[1])
        maxsize = np.max([xmax-xmin, ymax-ymin])
        plt.xlim(centre[1]-maxsize, centre[1]+maxsize)
        plt.ylim(centre[0]+maxsize, centre[0]-maxsize)
        plt.subplot(122)
        plt.imshow(np.ma.array(subtracted, mask = mask_unmasked | image_mask), norm='asinh', vmin=0, vmax=10, interpolation='none')
        plt.savefig(f'{output_dir}/7_maskedimage.png', bbox_inches='tight')
        plt.close()

    return mask_unmasked, combined_mask, mask_central_patch, shredded_flag

function img_out = mean_deconv(img, psf, it_num)
%MEAN_DECONV Mean-filter pre-smoothing followed by Richardson-Lucy deconvolution.
%
%   img_out = MEAN_DECONV(img, psf, it_num) first convolves the input image
%   with the supplied 1-D kernel along the first non-singleton dimension
%   (using MATLAB's built-in convn with the 'same' option so the output size
%   matches the input size), and then performs it_num iterations of
%   Richardson-Lucy deconvolution using the same kernel as the point-spread
%   function (PSF).
%
%   Inputs
%   ------
%   img     : 2-D image (or higher-dimensional array) to be deconvolved.
%   psf     : Convolution kernel, e.g. [0.5; 0.5] for a 2-tap mean filter.
%   it_num  : Number of Richardson-Lucy iterations (must be >= 1).
%
%   Output
%   ------
%   img_out : Deconvolved image, same size as the input.

% Step 1: Apply the 2-tap mean filter (or any 1-D kernel) via convn.
% The 'same' option keeps the output the same size as the input.
mean_img = convn(double(img), psf, 'same');

% Step 2: Richardson-Lucy deconvolution with the same kernel.
img_out = deconvlucy(mean_img, psf, it_num);

% Optional saturation clipping (12-bit images):
% img_out = img_out.*(img_out <= 4095) + 4095.*(img_out > 4095);
%% Rigid_Stitching_n_Shift_Correction.m
% Intra-slice rigid stitching of decoded strips (X-tiles) plus Oblique-plane
% (Z) lateral-shift correction for a DI-ASLM / dual-illumination optical
% sectioning stack.
%
% Pipeline
%   1. For every (section, slice) pair, read the resliced strip TIFFs
%      produced by Reslice_n_Deconv.m.
%   2. Rigidly stitch the strips along X by (a) flipping even-indexed strips
%      to account for the bidirectional scan, (b) compensating the vertical
%      (Y) offset via morphological dilation, and (c) blending the overlap
%      with a linear ramp mask.
%   3. Apply an inter-slice (Z) lateral shift with imtranslate, where the
%      per-slice offset is `slice_shift = pixel_size * cos(theta)`.
%   4. Optionally rescale the canvas to an isotropic pixel size.
%   5. Write the stitched / shifted plane to disk.
%
% All paths below are constructed relative to this script using fullfile(),
% so the script is portable across Windows / Linux / macOS. Place your
% resliced data under <repo>/Preprocessing/data/<sample_name>/Process/
% Section_decode_md/ before running.
tic
clc; close all; clear;

%% USER CONFIGURATION ---------------------------------------------------------
% Data root: parent folder that holds per-sample sub-folders.
% The bundled demo data lives in <repo>/demo_data/demo_Prepocessing.
script_dir        = fileparts(mfilename('fullpath'));
data_root         = fullfile(script_dir, '..', 'demo_data', 'demo_Prepocessing');

sample_name       = '260314';
channel           = 'CH1';

% Folder containing the per-(section, strip, slice) resliced TIFFs.
input_subdir      = fullfile('Reslice_n_Deconv');

% Section (Z tile index in the sample) and strip (X tile index) ranges.
begin_section     = 140;
end_section       = 140;
section_step      = 1;
begin_strip       = 48;
end_strip         = 49;

% Per-slice (within a section) range.
begin_slice       = 0;
end_slice         = 239;
slice_step        = 1;

% Per-strip geometry.
img_rows          = 1000;            % Y dimension (frame count along the stack)
img_cols          = 2560;             % X dimension (columns per frame)

% Rigid-stitching offsets.
% X_shift_or : vertical (Y) shift between adjacent strips, in pixels.
%              Start with 0 and adjust after visual inspection of the seam.
% Y_redundancy : horizontal (X) overlap between adjacent strips, in pixels.
X_shift_or        = -15;
Y_redundancy      = 108;

% Acquisition / sampling parameters.
capture_unit      = 1;                % micro-steps per capture
pixel_size        = 0.55;            % in-plane pixel size (microns)
output_pixel_size = 1;               % target pixel size after optional resize
resize_flag       = 0;               % 1 -> rescale to output_pixel_size
% --------------------------------------------------------------------------

%% Derived parameters -----------------------------------------------------------
% Inter-slice lateral shift = pixel_size * cos(theta), with theta = 38 deg
% (the half-angle of the dual-illumination optical path).
slice_shift = pixel_size * cos(38/180*pi) / capture_unit;

% Structuring element that performs a vertical (Y) shift of X_shift_or pixels
% when used with imdilate().
se = translate(strel(1), [X_shift_or 0]);

% Pre-compute the canvas width = (#strips * strip width) - total X overlap.
canvas_width = (end_strip - begin_strip + 1) * img_cols ...
             - (end_strip - begin_strip)     * Y_redundancy;

%% Main loop ------------------------------------------------------------------
for section = begin_section:section_step:end_section
    for slice = begin_slice:slice_step:end_slice
        % Canvas for the stitched plane.
        imgfinal = uint16(zeros(img_rows, canvas_width));

        for strip = begin_strip:end_strip
            strip_file_name = sprintf('%s_%05d_%d_%d_%s.tif', ...
                sample_name, section, strip, slice, channel);

            % One sub-folder per strip, e.g. 260314_CH1_00140_48.
            sub_folder_name = sprintf('%s_%s_%05d_%d', sample_name, channel, section, strip);
            input_subdir = fullfile('Reslice_n_Deconv', sub_folder_name);
            strip_file_path = fullfile(data_root, sample_name, input_subdir, ...
                strip_file_name);
            img_read = imread(strip_file_path);

            % Build a per-strip blending mask whose size equals the strip.
            mask = ones(img_rows, img_cols);
            if Y_redundancy >= 1
                % Left ramp: ramp up on the left Y_redundancy columns for
                % every strip except the first.
                if strip > begin_strip
                    for i = 1:Y_redundancy
                        mask(:, i) = i/(Y_redundancy + 1) * ones(img_rows, 1);
                    end
                end
                % Right ramp: ramp down on the right Y_redundancy columns
                % for every strip except the last.
                if strip < end_strip
                    for i = img_cols - Y_redundancy + 1:img_cols
                        mask(:, i) = (img_cols - i + 1)/(Y_redundancy + 1) ...
                            * ones(img_rows, 1);
                    end
                end
            end

            % Even-indexed strips are acquired in the opposite X direction,
            % so flip them vertically and apply the vertical shift.
            if mod(strip, 2) == 0
                img_read = flipud(img_read);
                img_read = imdilate(img_read, se);
            end

            % Place the masked, offset-corrected strip at its slot in the
            % canvas. Adjacent strips share Y_redundancy columns, and the
            % ramp mask blends them linearly to suppress seam artefacts.
            slot_start = (strip - begin_strip) * (img_cols - Y_redundancy) + 1;
            slot_end   = slot_start + img_cols - 1;
            img_add = uint16(zeros(img_rows, canvas_width));
            img_add(:, slot_start:slot_end) = uint16(double(img_read) .* mask);
            imgfinal = imgfinal + img_add;
        end

        % Inter-slice (Z) lateral-shift correction: translate the canvas
        % along X by (slice-1) * slice_shift pixels.
        imgfinal = imtranslate(imgfinal, [0 (slice - 1) * slice_shift], ...
                               'FillValues', 0);

        % Optional isotropic rescaling.
        if resize_flag == 1
            imgfinal_size = size(imgfinal);
            resizerate    = pixel_size / output_pixel_size;
            imgfinal = imresize(imgfinal, ...
                [round(resizerate * imgfinal_size(1) * capture_unit / pixel_size), ...
                 round(resizerate * imgfinal_size(2))]);
        end

        % Write the stitched / shift-corrected plane.
        output_subfolder_name = fullfile('Rigid_Stitching_n_Shear_Correction');
        section_folder_name = sprintf('%s_%s_%05d', sample_name, channel, section);
        output_folder_path = fullfile(data_root, sample_name, output_subfolder_name, ...
            section_folder_name);
        if ~exist(output_folder_path, 'dir')
            mkdir(output_folder_path);
        end
        output_file_name = sprintf('%s_%05d_%d_%s.tif', ...
            sample_name, section, 240 - slice, channel);
        output_file_path = fullfile(output_folder_path, output_file_name);
        imwrite(imgfinal, output_file_path, 'Compression', 'none');

        fprintf('Finished writing slice %05d\n', slice);
    end
end

elapsed_time = toc;
fprintf('运行耗时：%.4f 秒\n', elapsed_time);



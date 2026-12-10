%% Reslice_n_Deconv.m
% Reslice decoded frames into per-slice TIFF stacks and (optionally) apply a
% mean-filter + Richardson-Lucy deconvolution for dual-illumination optical
% path fusion.
%
% Pipeline
%   1. Read decoded .tif frames produced by decode_gpu.m for every MP4 within
%      a (section, strip) pair.
%   2. Reshape the block into a (Z, X, Y) volume, where Z is the frame index
%      and (X, Y) is the in-plane pixel grid.
%   3. For each Y-row, write a per-slice TIFF. When write_md_flag == 1, the
%      slice is first pre-smoothed and deconvolved via mean_deconv.m.
%
% All paths below are constructed relative to this script using fullfile(),
% so the script is portable across Windows / Linux / macOS. Place your raw
% decoded data under <repo>/Preprocessing/data/<sample_name>/decode/ before
% running.
tic
clc; close all; clear;

%% USER CONFIGURATION ---------------------------------------------------------
% Data root: the parent directory that holds per-sample sub-folders.
% The bundled demo data lives in <repo>/demo_data/demo_Prepocessing.
script_dir     = fileparts(mfilename('fullpath'));
data_root      = fullfile(script_dir, '..', 'demo_data', 'demo_Prepocessing');

sample_name    = '260314';            % Sample (directory) name
channel        = 'CH1';               % Channel tag (also a sub-folder name)

% Sub-folders inside <data_root>/<sample_name>/
decode_subdir      = 'decode_gpu';       % MP4-decoded frames
reslice_subdir     = fullfile('Process', 'Section_decode');   % Raw resliced stacks
reslice_md_subdir  = 'Reslice_n_Deconv'; % Mean + RL-deconvolved stacks

% Per-frame geometry of the decoded MP4
picturecols        = 2560;            % columns per frame (X direction)
picturerows        = 240;             % rows per frame    (Y direction)
frames_per_mp4     = 1000;            % frames contained in one MP4
mp4_number         = 1;               % number of MP4 files per (section, strip)

% Range of sections (Z index) and strips (X tile index) to process.
begin_section      = 140;
end_section        = 140;
section_step       = 1;
begin_strip        = 48;
end_strip          = 49;

% write_md_flag: 1 -> write mean-filter + RL-deconvolved volumes;
%                0 -> write only the raw resliced volumes.
write_md_flag      = 1;

% Deconvolution parameters forwarded to mean_deconv.m
deconv_kernel      = [0.5; 0.5];      % 2-tap mean filter along Z
deconv_iters       = 2;               % Richardson-Lucy iterations
% --------------------------------------------------------------------------

%% Resolve paths --------------------------------------------------------------
decode_folder_path  = fullfile(data_root, sample_name, decode_subdir);
reslice_folder_path = fullfile(data_root, sample_name, reslice_subdir);
reslice_md_folder_path = fullfile(data_root, sample_name, reslice_md_subdir);


if ~exist(reslice_md_folder_path, 'dir'); mkdir(reslice_md_folder_path); end

% Total Z (frame) length of one strip.
total_frames = frames_per_mp4 * mp4_number;

%% Main loop ------------------------------------------------------------------
% Outer loop over sections (Z index) and strips (X-tile index).
for section = begin_section:section_step:end_section
    section_folder_name = sprintf('%s_%s_%05d', sample_name, channel, section);
    decode_section_folder_path = fullfile(decode_folder_path, section_folder_name);

    for strip = begin_strip:end_strip
        % Allocate the (Y, X, Z) buffer that gathers every decoded frame of
        % this strip into one contiguous volume.
        img_raw = uint16(zeros(picturerows, picturecols, total_frames));
        % One sub-folder per strip, e.g. 260314_CH1_00140_48.
        strip_name = sprintf('%s_%s_%05d_%d', sample_name, channel, section, strip);
        strip_md_folder_path = fullfile(reslice_md_folder_path, strip_name);
        if ~exist(strip_md_folder_path, 'dir'); mkdir(strip_md_folder_path); end

        for mp4_index = 1:mp4_number
            % Each MP4 was decoded into a separate sub-folder.
            decode_mp4_folder_name = sprintf('%s_%05d_%d_%s_%d', ...
                sample_name, section, strip, channel, mp4_index - 1);

            for frame_index = 1:frames_per_mp4
                frame_file_name  = sprintf('%d.tif', frame_index);
                frame_file_path  = fullfile(decode_section_folder_path, ...
                    decode_mp4_folder_name, frame_file_name);
                img_raw(:, :, frames_per_mp4 * (mp4_index - 1) + frame_index) ...
                    = imread(frame_file_path);
            end
        end

        % Reorder the (Y, X, Z) volume into (Z, X, Y) so the Z dimension is
        % contiguous in memory; one row along the third axis corresponds to
        % one optical slice of the full strip stack.
        img_raw_reslice = permute(img_raw, [3 2 1]);

        % Parallel loop: write one TIFF per Y-row (per optical slice).
        % Slice indices increase from the surface (top) toward the depth.
        parfor i = 1:picturerows
            img_reslice = img_raw_reslice(:, :, i);
            reslice_file_name = sprintf('%s_%05d_%d_%d_%s.tif', ...
                sample_name, section, strip, i - 1, channel);

            if write_md_flag == 0
                reslice_file_path = fullfile(reslice_folder_path, reslice_file_name);
                imwrite(img_reslice, reslice_file_path, 'Compression', 'none');
            else
                reslice_md_file_path = fullfile(strip_md_folder_path, reslice_file_name);
                % Apply 2-tap mean pre-smoothing followed by RL deconvolution.
                img_reslice_md = mean_deconv(img_reslice, deconv_kernel, deconv_iters);
                imwrite(uint16(img_reslice_md), reslice_md_file_path, 'Compression', 'none');
            end

            fprintf('Finished reslicing row %d\n', i - 1);
        end
    end
end

elapsed_time = toc;
fprintf('运行耗时：%.4f 秒\n', elapsed_time);


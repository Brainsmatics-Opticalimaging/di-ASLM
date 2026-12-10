%% decode_gpu.m
% Decode every (section, strip, MP4) HEVC-encoded MP4 file under the sample's
% channel folder into per-frame 16-bit grayscale TIFFs using ffmpeg with the
% NVIDIA HEVC hardware decoder (hevc_cuvid).
%
% Expected layout
%   INPUT  : <data_root>/<sample>/<channel>/<sample>_<channel>_<section>/*.mp4
%   OUTPUT : <data_root>/<sample>/decode/<sample>_<channel>_<section>/<mp4>/%d.tif
%
% All paths are constructed with fullfile() and the ffmpeg output pattern
% uses the native filesep, so the script works on Windows, Linux, and macOS.
tic
clc; close all; clear;

%% USER CONFIGURATION ---------------------------------------------------------
% Data root: parent folder that holds per-sample sub-folders.
% The bundled demo data lives in <repo>/demo_data/demo_Prepocessing.
script_dir      = fileparts(mfilename('fullpath'));
data_root       = fullfile(script_dir, '..', 'demo_data', 'demo_Prepocessing');

sample_name     = '260314';
channel         = 'CH1';
decode_subdir   = 'decode_gpu';

% ffmpeg: the demo ships ffmpeg.exe on Windows. On Linux/macOS install ffmpeg
% yourself (see README) and leave this as 'ffmpeg'.
if ispc
    ffmpeg_exe  = fullfile(data_root, 'ffmpeg.exe');
else
    ffmpeg_exe  = 'ffmpeg';
end

% Range of input MP4s to process (demo: section 140, strips 48-49, one MP4 each).
begin_section   = 140;
end_section     = 140;
section_step    = 1;
begin_strip     = 48;
end_strip       = 49;
file_number     = 1;             % MP4 files per (section, strip)
% --------------------------------------------------------------------------

input_root          = fullfile(data_root, sample_name, channel);
decode_folder_root  = fullfile(data_root, sample_name, decode_subdir);

if ~exist(decode_folder_root, 'dir'); mkdir(decode_folder_root); end

for section = begin_section:section_step:end_section
    section_folder_name        = sprintf('%s_%s_%05d', sample_name, channel, section);
    decode_section_folder_path = fullfile(decode_folder_root, section_folder_name);
    input_section_folder_path  = fullfile(input_root, section_folder_name);

    if ~exist(decode_section_folder_path, 'dir')
        mkdir(decode_section_folder_path);
    end

    for strip = begin_strip:end_strip
        for file_index = 1:file_number
            % Build the input MP4 path.
            mp4_name        = sprintf('%s_%05d_%d_%s_%d.mp4', ...
                sample_name, section, strip, channel, file_index - 1);
            input_file_path = fullfile(input_section_folder_path, mp4_name);

            % Output folder for the decoded TIFF sequence.
            output_folder_path = fullfile(decode_section_folder_path, mp4_name(1:end-4));
            if ~exist(output_folder_path, 'dir')
                mkdir(output_folder_path);
            end

            % ffmpeg invocation with NVIDIA HEVC hardware decoder.
            % The output pattern uses filesep so it works on every platform.
            output_pattern = fullfile(output_folder_path, '%d.tif');
            cmd = sprintf('"%s" -c:v hevc_cuvid -i "%s" -pix_fmt gray16le "%s"', ...
                ffmpeg_exe, input_file_path, output_pattern);
            system(cmd);
        end
    end
end

elapsed_time = toc;
fprintf('运行耗时：%.4f 秒\n', elapsed_time);


clc;
clear;
close all;

% CAN SURFACE DEFECT IMAGE PROCESSING

% Input and Output Folders
inputFolder = 'raw_images';
processedFolder = 'processed_images';

% Create processed_images folder if it doesn't exist

if ~exist(processedFolder,'dir')
    mkdir(processedFolder);
end

%%-----------------------
% STEP 1: FIND ALL IMAGES

jpgFiles = dir(fullfile(inputFolder,'*.jpg'));
jpegFiles = dir(fullfile(inputFolder,'*.jpeg'));
pngFiles = dir(fullfile(inputFolder,'*.png'));

% Combine all image files

files = [jpgFiles; jpegFiles; pngFiles];

numImages = length(files);

disp('========================================');
fprintf('Total images found: %d\n', numImages);
disp('========================================');


%% -------------------------
% STEP 2: DISPLAY FIRST IMAGE

if numImages > 0

    firstImagePath = fullfile( ...
        inputFolder, ...
        files(1).name);

    img = imread(firstImagePath);

    figure;
    imshow(img);

    title(['First Image: ', files(1).name]);

else

    error('No images found inside raw_images folder!');

end


%% ------------------------
% STEP 3: PROCESS ALL IMAGES

for i = 1:numImages

    % Get image path
    inputPath = fullfile( ...
        inputFolder, ...
        files(i).name);

    % Read image
    img = imread(inputPath);


    %% Resize all images
    resized = imresize(img,[256 256]);


    %% Convert to Grayscale

    if size(resized,3) == 3
        gray = rgb2gray(resized);
    else
        gray = resized;

    end


    %% Gaussian Blur
    blur = imgaussfilt(gray,2);


    %% CLAHE Contrast Enhancement
    enhanced = adapthisteq(blur);


    %% Save Processed Image

    outputPath = fullfile( ...
        processedFolder, ...
        ['processed_',num2str(i,'%03d'),'.png']);

    imwrite(enhanced,outputPath);


    %% Show Progress

    fprintf('Processed image %d of %d\n', ...
        i,numImages);

end


%% ------------------
% FINAL MESSAGE

disp('========================================');
disp('ALL IMAGES PROCESSED SUCCESSFULLY!');
disp('========================================');

fprintf('Processed images saved in: %s\n', ...
    processedFolder);

%% ----------------------------
% STEP 4: DEFECT SEGMENTATION

% Folder containing processed images
inputProcessedFolder = 'processed_images';

% Folder for defect masks
maskFolder = 'defect_masks';

% Folder for detected defect images
detectedFolder = 'detected_defects';


% Create folders

if ~exist(maskFolder,'dir')
    mkdir(maskFolder);
end

if ~exist(detectedFolder,'dir')
    mkdir(detectedFolder);
end


% Get all processed PNG images

processedFiles = dir(fullfile( ...
    inputProcessedFolder,'*.png'));

numProcessedImages = length(processedFiles);

fprintf('\n========================================\n');
fprintf('Starting defect segmentation...\n');
fprintf('Total processed images: %d\n', ...
    numProcessedImages);
fprintf('========================================\n');


%% Process every image
for i = 1:numProcessedImages

    % Read processed image

    inputPath = fullfile( ...
        inputProcessedFolder, ...
        processedFiles(i).name);

    img = imread(inputPath);


    %% --------------------------------------------------------
    % STEP 4.1: THRESHOLDING
    %% --------------------------------------------------------

    % Adaptive threshold

    T = adaptthresh(img,0.5);

    bw = imbinarize(img,T);


    %% --------------------------------------------------------
    % STEP 4.2: INVERT IMAGE
   
    % Defects generally appear as darker regions
    bw = ~bw;


    %% --------------------------------------------------------
    % STEP 4.3: MORPHOLOGICAL CLEANING
    
    % Remove small noise
    bw = bwareaopen(bw,20);


    % Morphological opening
    se = strel('disk',2);
    bw = imopen(bw,se);


    % Morphological closing
    bw = imclose(bw,se);


    %% --------------------------------------------------------
    % STEP 4.4: SAVE DEFECT MASK
  
    maskPath = fullfile( ...
        maskFolder, ...
        ['mask_',num2str(i,'%03d'),'.png']);

    imwrite(bw,maskPath);


    %% --------------------------------------------------------
    % STEP 4.5: FIND DEFECT BOUNDARIES
    boundaries = bwboundaries(bw);

    % Convert grayscale image to RGB
    result = repmat(img,[1 1 3]);

    % Draw boundaries
    for k = 1:length(boundaries)
        boundary = boundaries{k};

        % Red boundary

        result = insertShape( ...
            result, ...
            'Line', ...
            [boundary(:,2), boundary(:,1)], ...
            'Color','red', ...
            'LineWidth',2);

    end


    %% --------------------------------------------------------
    % STEP 4.6: SAVE DETECTED IMAGE

    detectedPath = fullfile( ...
        detectedFolder, ...
        ['detected_',num2str(i,'%03d'),'.png']);

    imwrite(result,detectedPath);


    fprintf('Segmented image %d of %d\n', ...
        i,numProcessedImages);

end


fprintf('\n========================================\n');
fprintf('DEFECT SEGMENTATION COMPLETED!\n');
fprintf('========================================\n');
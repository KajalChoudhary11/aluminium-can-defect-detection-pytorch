
%% STEP 2: SPLIT ORIGINAL DATASET
clc; clear; close all;
rng(42);  % Reproducible split

inputFolder = 'labeled_dataset';
outputFolder = 'dataset_split';

classes = {'scratch','dent','hole','stain'};
validExtensions = {'.jpg','.jpeg','.png','.bmp','.tif','.tiff'};

% Check input folder
if ~isfolder(inputFolder)
    error('labeled_dataset folder nahi mila.');
end

% Do not overwrite an existing split
if isfolder(outputFolder)
    error(['dataset_split already exists. Check its contents first. ' ...
           'Rename or remove it before creating a fresh split.']);
end

% Create output structure
sets = {'train','validation','test'};

for s = 1:numel(sets)
    for c = 1:numel(classes)
        mkdir(fullfile(outputFolder,sets{s},classes{c}));
    end
end

splitNames = {};
splitClasses = {};
splitSets = {};
splitCounts = [];

fprintf('\n===== DATASET SPLIT =====\n');

for c = 1:numel(classes)
    className = classes{c};
    classFolder = fullfile(inputFolder,className);

    if ~isfolder(classFolder)
        error('Missing class folder: %s',classFolder);
    end

    listing = dir(classFolder);
    files = {};

    % Collect valid image files and check readability
    for i = 1:numel(listing)
        if listing(i).isdir
            continue;
        end

        [~,~,ext] = fileparts(listing(i).name);
        if ~any(strcmpi(ext,validExtensions))
            continue;
        end

        filePath = fullfile(classFolder,listing(i).name);

        try
            img = imread(filePath);
            if isempty(img)
                error('Empty image');
            end
        catch
            error('Unreadable image: %s',filePath);
        end

        files{end+1} = listing(i).name;
    end

    n = numel(files);

    if n < 3
        error(['Class %s has only %d readable images. ' ...
               'At least 3 are needed for train/validation/test.'], ...
               className,n);
    end

    % Approx. 70/15/15, keeping all three sets non-empty
    nTrain = max(1,floor(0.70*n));
    nVal = max(1,floor(0.15*n));

    if nTrain + nVal >= n
        nTrain = n - 2;
        nVal = 1;
    end

    nTest = n - nTrain - nVal;

    % Shuffle images within each class
    order = randperm(n);

    trainIdx = order(1:nTrain);
    valIdx = order(nTrain+1:nTrain+nVal);
    testIdx = order(nTrain+nVal+1:end);

    indices = {trainIdx,valIdx,testIdx};

    for s = 1:numel(sets)
        destinationFolder = fullfile(outputFolder,sets{s},className);

        for j = 1:numel(indices{s})
            filename = files{indices{s}(j)};
            sourcePath = fullfile(classFolder,filename);
            destinationPath = fullfile(destinationFolder,filename);

            copyfile(sourcePath,destinationPath);

            splitNames{end+1,1} = filename;
            splitClasses{end+1,1} = className;
            splitSets{end+1,1} = sets{s};
            splitCounts(end+1,1) = 1;
        end
    end

    fprintf('%-12s | Total: %3d | Train: %3d | Val: %3d | Test: %3d\n', ...
        className,n,nTrain,nVal,nTest);
end

% Save a record of every split assignment
T = table(splitNames,splitClasses,splitSets,splitCounts, ...
    'VariableNames',{'Filename','Class','Set','Count'});

writetable(T,fullfile(outputFolder,'split_manifest.csv'));

fprintf('\nSplit completed successfully.\n');
fprintf('Train images: %d\n',sum(strcmp(T.Set,'train')));
fprintf('Validation images: %d\n',sum(strcmp(T.Set,'validation')));
fprintf('Test images: %d\n',sum(strcmp(T.Set,'test')));
fprintf('Manifest saved: %s\n', ...
    fullfile(outputFolder,'split_manifest.csv'));

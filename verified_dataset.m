
%% STEP 1: VERIFY LABELLED DATASET
clc; clear; close all;

inputFolder = 'labeled_dataset';
reportFile = 'dataset_verification_report.csv';

classes = {'scratch','dent','hole','stain'};
validExtensions = {'.jpg','.jpeg','.png','.bmp','.tif','.tiff'};

if ~isfolder(inputFolder)
    error('labeled_dataset folder nahi mila. inputFolder ka path check karo.');
end

allNames = {};
allClasses = {};
allWidths = [];
allHeights = [];
allChannels = [];
allBytes = [];
allStatus = {};
allMessages = {};

fprintf('\n===== DATASET VERIFICATION =====\n');

for c = 1:numel(classes)
    className = classes{c};
    classFolder = fullfile(inputFolder,className);

    if ~isfolder(classFolder)
        warning('Class folder missing: %s',classFolder);
        continue;
    end

    listing = dir(classFolder);
    count = 0;
    badCount = 0;

    for i = 1:numel(listing)
        if listing(i).isdir
            continue;
        end

        [~,~,ext] = fileparts(listing(i).name);
        if ~any(strcmpi(ext,validExtensions))
            continue;
        end

        filePath = fullfile(classFolder,listing(i).name);
        count = count + 1;

        width = NaN;
        height = NaN;
        channels = NaN;
        bytes = listing(i).bytes;
        status = 'OK';
        message = 'Readable';

        try
            img = imread(filePath);
            info = imfinfo(filePath);

            height = size(img,1);
            width = size(img,2);
            channels = size(img,3);

            if isempty(img) || width < 1 || height < 1
                error('Image is empty or invalid.');
            end

            if numel(info) > 1
                message = 'Readable; multi-frame file';
            end

        catch ME
            status = 'ERROR';
            message = ME.message;
            badCount = badCount + 1;
        end

        allNames{end+1,1} = listing(i).name;
        allClasses{end+1,1} = className;
        allWidths(end+1,1) = width;
        allHeights(end+1,1) = height;
        allChannels(end+1,1) = channels;
        allBytes(end+1,1) = bytes;
        allStatus{end+1,1} = status;
        allMessages{end+1,1} = message;
    end

    fprintf('%-12s : %d images | %d unreadable\n', ...
        className,count,badCount);
end

T = table(allNames,allClasses,allWidths,allHeights, ...
    allChannels,allBytes,allStatus,allMessages, ...
    'VariableNames',{'Filename','Class','Width','Height', ...
    'Channels','FileBytes','Status','Message'});

writetable(T,reportFile);

fprintf('\nTotal checked: %d\n',size(T,1));
fprintf('Readable: %d\n',sum(strcmp(T.Status,'OK')));
fprintf('Unreadable: %d\n',sum(strcmp(T.Status,'ERROR')));
fprintf('Report saved: %s\n',reportFile);

disp(' ');
disp('===== CLASS COUNTS =====');
for c = 1:numel(classes)
    idx = strcmp(T.Class,classes{c});
    fprintf('%-12s : %d total, %d readable\n', ...
        classes{c},sum(idx),sum(idx & strcmp(T.Status,'OK')));
end

fprintf('\nVerification complete. Inspect the CSV report.\n');


%% STEP 3: RESNET-18 TRANSFER LEARNING
clc;
clear;
close all;
rng(42);

%% 1. Folders
dataFolder = 'dataset_split';
modelFile = 'trained_defect_model.mat';

trainFolder = fullfile(dataFolder,'train');
valFolder   = fullfile(dataFolder,'validation');

if ~isfolder(trainFolder) || ~isfolder(valFolder)
    error('dataset_split/train or validation folder nahi mila.');
end

%% 2. Load image datasets
imdsTrain = imageDatastore(trainFolder, ...
    'IncludeSubfolders',true, ...
    'LabelSource','foldernames');

imdsVal = imageDatastore(valFolder, ...
    'IncludeSubfolders',true, ...
    'LabelSource','foldernames');

classNames = categories(imdsTrain.Labels);
numClasses = numel(classNames);

fprintf('Training images: %d\n',numel(imdsTrain.Files));
fprintf('Validation images: %d\n',numel(imdsVal.Files));
fprintf('Classes: %d\n',numClasses);
disp(classNames);

if numClasses ~= 4
    error('Expected 4 classes. Check class folders.');
end

% Ensure validation has the same class categories
imdsVal.Labels = categorical(string(imdsVal.Labels),classNames);

%% 3. Load pretrained ResNet-18
net = resnet18;
inputSize = net.Layers(1).InputSize;

fprintf('Network input size: %d x %d x %d\n', ...
    inputSize(1),inputSize(2),inputSize(3));

%% 4. Create layer graph and identify final layers
lgraph = layerGraph(net);
layers = lgraph.Layers;

fcName = '';
classLayerName = '';

for i = 1:numel(layers)
    if isa(layers(i),'nnet.cnn.layer.FullyConnectedLayer')
        fcName = layers(i).Name;
    end

    if isa(layers(i),'nnet.cnn.layer.ClassificationOutputLayer')
        classLayerName = layers(i).Name;
    end
end

if isempty(fcName) || isempty(classLayerName)
    error(['Could not identify the final fully connected or ' ...
        'classification layer. Inspect layerGraph(net).Layers.']);
end

fprintf('Replacing fully connected layer: %s\n',fcName);
fprintf('Replacing classification layer: %s\n',classLayerName);

newFC = fullyConnectedLayer(numClasses, ...
    'Name','defect_fc', ...
    'WeightLearnRateFactor',10, ...
    'BiasLearnRateFactor',10);

lgraph = replaceLayer(lgraph,fcName,newFC);

%% 5. Handle class imbalance using class weights
counts = countcats(imdsTrain.Labels);
counts = counts(:);

if any(counts == 0)
    error('At least one class has no training images.');
end

classWeights = sum(counts) ./ (numClasses .* counts);

disp('Training class counts:');
disp(table(classNames,counts,classWeights, ...
    'VariableNames',{'Class','Count','Weight'}));

newClassLayer = classificationLayer( ...
    'Name',classLayerName, ...
    'Classes',classNames, ...
    'ClassWeights',classWeights);

lgraph = replaceLayer(lgraph,classLayerName,newClassLayer);

%% 6. Augment training images only
augmenter = imageDataAugmenter( ...
    'RandRotation',[-10 10], ...
    'RandXReflection',true);

augTrain = augmentedImageDatastore( ...
    inputSize(1:2),imdsTrain, ...
    'DataAugmentation',augmenter, ...
    'ColorPreprocessing','gray2rgb');

% Validation: resize only; no random augmentation
augVal = augmentedImageDatastore( ...
    inputSize(1:2),imdsVal, ...
    'ColorPreprocessing','gray2rgb');

%% 7. Training options (CPU)
miniBatchSize = 4;
validationFrequency = max(1,floor(numel(imdsTrain.Files)/miniBatchSize));

options = trainingOptions('sgdm', ...
    'InitialLearnRate',1e-4, ...
    'MaxEpochs',10, ...
    'MiniBatchSize',miniBatchSize, ...
    'Shuffle','every-epoch', ...
    'ValidationData',augVal, ...
    'ValidationFrequency',validationFrequency, ...
    'Verbose',true, ...
    'Plots','training-progress', ...
    'ExecutionEnvironment','cpu');

%% 8. Train model
fprintf('\n===== RESNET-18 TRAINING STARTED =====\n');

[trainedNet,trainInfo] = trainNetwork( ...
    augTrain,lgraph,options);

fprintf('\n===== TRAINING COMPLETED =====\n');

%% 9. Save model and training information
save(modelFile,'trainedNet','trainInfo','classNames', ...
    'inputSize','classWeights','-v7.3');

fprintf('Model saved to: %s\n',modelFile);
fprintf('Next: run step4_evaluate_model.m\n');

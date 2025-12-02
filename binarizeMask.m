clc; 
close all; 
clear;

%% LOAD & VISUALIZE TRAINING DATA 

% Folder containing x*.tif files
trainFolder = fullfile('DeepD3_Training_Validation_TIFF','DeepD3_Training');

% Get list of all files starting with 'x' and ending with .tif
files = dir(fullfile(trainFolder, 'x*.tif'));
n = numel(files);

fprintf('Found %d x*.tif training files\n', n);

%% Training Data: raw images (frame 13)
cols = 6; % 6 images per row
rows = ceil(n / cols);

figure;
for k = 1:n
    fname = fullfile(trainFolder, files(k).name);

    % Raw Data Frame (frame 13)
    I = imread(fname, 13);

    subplot(rows, cols, k);
    imshow(I, []);                 
    title(files(k).name, 'Interpreter', 'none');
end

sgtitle('Autoscaled Raw Images (frame 13)');

%% Ground Truth Mask Data Dendrite (frame 14)
figure;
for k = 1:n
    fname = fullfile(trainFolder, files(k).name);
    I = imread(fname, 14);    % dendrite mask
    subplot(rows, cols, k);
    imshow(I, []);                 
    title(files(k).name, 'Interpreter', 'none');
end
sgtitle('Dendrite Mask Data (frame 14)');

%% Ground Truth Mask Data Spine Formation (frame 15)
figure;
for k = 1:n
    fname = fullfile(trainFolder, files(k).name);
    I = imread(fname, 15);    % spine mask
    subplot(rows, cols, k);
    imshow(I, []);                 
    title(files(k).name, 'Interpreter', 'none');
end
sgtitle('Spine Mask Data (frame 15)');

%% Validation Data 
valFolder = fullfile('DeepD3_Training_Validation_TIFF','DeepD3_Validation');
valExampleFile = fullfile(valFolder,'x0.tif');
info = imfinfo(valExampleFile); 
fprintf('\nValidation example x0.tif has %d frames\n', numel(info));

validationImage = imread(valExampleFile,13);
figure;
imshow(validationImage, []);
title('Validation Image: x0.tif (frame 13)', 'Interpreter', 'none');


%% BUILD TRAINING DATA FOR ML
% Use training set to create pixel-wise training samples:
%   Features: [raw_intensity, local_mean]
%   Label: 0 = background, 1 = dendrite, 2 = spine

allFeatures = [];
allLabels   = [];

for k = 1:n
    fname = fullfile(trainFolder, files(k).name);

    % Read frames
    raw       = imread(fname, 13);          % raw image
    dendMask  = imread(fname, 14) > 0;      % dendrite mask
    spineMask = imread(fname, 15) > 0;      % spine mask

    % Build label map: 0 = background, 1 = dendrite, 2 = spine
    labelMap = zeros(size(raw), 'uint8');
    labelMap(dendMask)  = 1;
    labelMap(spineMask) = 2;

    % Normalize raw to [0,1] manually
    rawDouble = double(raw);
    rawDouble = rawDouble - min(rawDouble(:));
    denom = max(rawDouble(:));
    if denom > 0
        rawNorm = rawDouble / denom;
    else
        rawNorm = rawDouble;
    end

    % Features: intensity + multi-scale + edges 
    % 3x3 mean
    k3 = ones(3,3) / 9;
    mean3 = conv2(rawNorm, k3, 'same');

    % 5x5 mean
    k5 = ones(5,5) / 25;
    mean5 = conv2(rawNorm, k5, 'same');

    % Local variance (3x3) -> std
    mean_sq = conv2(rawNorm.^2, k3, 'same');
    var3 = max(mean_sq - mean3.^2, 0);
    std3 = sqrt(var3);

    % Simple gradient magnitude (edges)
    gx = conv2(rawNorm, [1 -1], 'same');
    gy = conv2(rawNorm, [1; -1], 'same');
    gradMag = sqrt(gx.^2 + gy.^2);

    % Flatten all features
    f1 = rawNorm(:);    % intensity
    f2 = mean3(:);      % 3x3 mean
    f3 = mean5(:);      % 5x5 mean
    f4 = std3(:);       % local std
    f5 = gradMag(:);    % gradient magnitude

    F  = [f1 f2 f3 f4 f5];
    L  = labelMap(:);

    % Indices per class
    idxBg    = find(L == 0);
    idxDend  = find(L == 1);
    idxSpine = find(L == 2);

    % How many pixels per class to sample from THIS image
    perBg    = 1500;
    perDend  = 2000;
    perSpine = 2500;

    if ~isempty(idxBg)
        idxBg = idxBg(randperm(numel(idxBg), min(perBg, numel(idxBg))));
    else
        idxBg = [];
    end

    if ~isempty(idxDend)
        idxDend = idxDend(randperm(numel(idxDend), min(perDend, numel(idxDend))));
    else
        idxDend = [];
    end

    if ~isempty(idxSpine)
        idxSpine = idxSpine(randperm(numel(idxSpine), min(perSpine, numel(idxSpine))));
    else
        idxSpine = [];
    end


    % Combine balanced indices
    idxAll = [idxBg; idxDend; idxSpine];

    allFeatures = [allFeatures; F(idxAll,:)];
    allLabels   = [allLabels;   L(idxAll)];
end

fprintf('\nTotal sampled pixels for training (balanced): %d\n', numel(allLabels));

% Convert numeric labels to categorical for fitctree
allLabelsCat = categorical(allLabels, [0 1 2], ...
    {'background','dendrite','spine'});


%% 3. TRAIN DECISION TREE (ML MODEL) 

fprintf('\nTraining decision tree classifier on pixel features...\n');
fprintf('\nTraining ensemble of decision trees (bagging)...\n');

template = templateTree( ...
    'MaxNumSplits', 100, ...   % deeper trees
    'MinLeafSize', 10);        % avoid overfitting tiny regions

treeModel = fitcensemble(allFeatures, allLabelsCat, ...
    'Method','Bag', ...
    'NumLearningCycles', 150, ...   % more trees
    'Learners', template, ...
    'Prior','uniform');             % treat classes equally

fprintf('Training complete.\n');


%% 4. APPLY MODEL TO A VALIDATION IMAGE 

% Choose one validation file (x0.tif here)
valFile = fullfile(valFolder, 'x0.tif');

% Use frames you determined are valid:
valRaw       = imread(valFile, 25);
valDendMask  = imread(valFile, 26) > 0;
valSpineMask = imread(valFile, 27) > 0;

% Check GT has actual pixels
fprintf('\nGT dendrite pixels: %d\n', nnz(valDendMask));
fprintf('GT spine pixels:    %d\n', nnz(valSpineMask));

% Build ground truth label map for validation
valLabelGT = zeros(size(valRaw), 'uint8');
valLabelGT(valDendMask)  = 1;
valLabelGT(valSpineMask) = 2;

% Normalize raw
valRawDouble = double(valRaw);
valRawDouble = valRawDouble - min(valRawDouble(:));
denom = max(valRawDouble(:));
if denom > 0
    valRawNorm = valRawDouble / denom;
else
    valRawNorm = valRawDouble;
end

% Validation features: same as training

% 3x3 mean
k3 = ones(3,3) / 9;
valMean3 = conv2(valRawNorm, k3, 'same');

% 5x5 mean
k5 = ones(5,5) / 25;
valMean5 = conv2(valRawNorm, k5, 'same');

% Local variance/std (3x3)
valMeanSq = conv2(valRawNorm.^2, k3, 'same');
valVar3   = max(valMeanSq - valMean3.^2, 0);
valStd3   = sqrt(valVar3);

% Gradient magnitude
valGx = conv2(valRawNorm, [1 -1], 'same');
valGy = conv2(valRawNorm, [1; -1], 'same');
valGradMag = sqrt(valGx.^2 + valGy.^2);

% Flatten to match training features
f1v = valRawNorm(:);
f2v = valMean3(:);
f3v = valMean5(:);
f4v = valStd3(:);
f5v = valGradMag(:);

Fval = [f1v f2v f3v f4v f5v];

% Predict labels and class scores using trained ensemble
[predLabelsCat, scores] = predict(treeModel, Fval);

% DEBUG: what classes is the model predicting? 
tabPred = tabulate(predLabelsCat);
disp('Predicted class distribution on validation image:');
disp(tabPred);

% Class indices in the score matrix
classNames = treeModel.ClassNames;          % categorical array
bgIdx    = find(classNames == 'background');
dendIdx  = find(classNames == 'dendrite');
spineIdx = find(classNames == 'spine');

bgScore    = scores(:, bgIdx);
dendScore  = scores(:, dendIdx);
spineScore = scores(:, spineIdx);

% Image size
[h, w] = size(valRaw);

% 1) DENDRITE PREDICTION (2D MASK) 
isDendVec = (predLabelsCat == 'dendrite');   % vector
isDendImg = reshape(isDendVec, [h, w]);      % 2D dendrite mask

% 2) SPINE DETECTION AROUND (GOOD) DENDRITE

% Use distance to dendrite instead of convolutions to define a clean band
distMap = bwdist(isDendImg);

% allow spines between 2 and 7 px away from shaft
spineBand = (distMap > 1) & (distMap <= 7);

% class score images
spineScoreImg = reshape(spineScore, [h, w]);
dendScoreImg  = reshape(dendScore,  [h, w]);
bgScoreImg    = reshape(bgScore,    [h, w]);

fprintf('Pixels in spineBand: %d\n', nnz(spineBand));

% INTENSITY + PROBABILITY (ADAPTIVE THRESHOLDS)

% only look inside band for statistics
bandIntVals   = valRawNorm(spineBand);
bandScoreVals = spineScoreImg(spineBand);

if ~isempty(bandIntVals)
    % more permissive than GT; 60th percentile of intensity
    intThresh   = prctile(bandIntVals, 60);
else
    intThresh = 0;
end

if ~isempty(bandScoreVals)
    % relative threshold on spine score (again, 60th percentile)
    scoreThresh = prctile(bandScoreVals, 60);
else
    scoreThresh = 0.4;
end

fprintf('Intensity threshold in band: %.3f\n', intThresh);
fprintf('Spine score threshold in band: %.3f\n', scoreThresh);

% candidate spine pixels:
% - inside the band
% - bright enough
% - reasonably likely to be spine (but not forcing it to beat dendrite)
candSpine = spineBand & ...
            (valRawNorm   >= intThresh) & ...
            (spineScoreImg >= scoreThresh) & ...
            (spineScoreImg > bgScoreImg);   % at least better than background

fprintf('Candidate spine pixels before clustering: %d\n', nnz(candSpine));

% 4) SOFT CLUSTERING
neighKernel  = ones(3,3);
neighCount   = conv2(double(candSpine), neighKernel, 'same');
minNeighbors = 1;     % very permissive → higher recall

isSpineImg = candSpine & (neighCount >= minNeighbors);
fprintf('Spine pixels after clustering: %d\n', nnz(isSpineImg));

% 5) REGION FILTERING (KEEP "BLOBBY" SPINES) 
CC    = bwconncomp(isSpineImg);
stats = regionprops(CC, 'Area', 'Eccentricity', 'Solidity', 'PixelIdxList');

minArea = 3;          % keep small blobs
maxArea = 500;        % reject huge junk
maxEcc  = 0.95;       % avoid very elongated regions
minSol  = 0.6;        % prefer compact blobs

cleanMask = false(size(isSpineImg));
for i = 1:numel(stats)
    A = stats(i).Area;
    E = stats(i).Eccentricity;
    S = stats(i).Solidity;

    if A >= minArea && A <= maxArea && E <= maxEcc && S >= minSol
        cleanMask(stats(i).PixelIdxList) = true;
    end
end

% 6) GROW TO GT-LIKE SIZE WITHOUT MERGING EVERYTHING 
seDilate = strel('disk', 4);   % smaller than your original 8
seClose  = strel('disk', 1);

bigSpine = imdilate(cleanMask, seDilate); 
bigSpine = imclose(bigSpine, seClose);    
bigSpine = bigSpine & spineBand;          % stay near dendrite
bigSpine = imfill(bigSpine, 'holes');

isSpineImg = bigSpine;

fprintf('Final spine pixels: %d\n', nnz(isSpineImg));

% For debug
isSpineVec = isSpineImg(:);
fprintf('Pred dendrite pixels (flat): %d\n', nnz(isDendVec));
fprintf('Pred spine pixels (flat):    %d\n', nnz(isSpineVec));

% 5) BUILD FINAL LABEL MASK 
valLabelPred = zeros(h, w, 'uint8');
valLabelPred(isDendImg)  = 1;
valLabelPred(isSpineImg) = 2;


%% COMPUTE DICE SCORES 
gtDend  = (valLabelGT   == 1);
gtSpine = (valLabelGT   == 2);
prDend  = (valLabelPred == 1);
prSpine = (valLabelPred == 2);

diceDend  = diceCoef(gtDend,  prDend);
diceSpine = diceCoef(gtSpine, prSpine);

fprintf('\nValidation results on x0.tif:\n');
fprintf('  Dice (dendrite) = %.3f\n', diceDend);
fprintf('  Dice (spine)    = %.3f\n', diceSpine);


%% VISUALIZE GT VS PREDICTION 
figure;
subplot(2,3,1); imshow(valRaw, []);      title('Validation Raw (frame 25)');
subplot(2,3,2); imshow(gtDend, []);      title('GT Dendrite (frame 26)');
subplot(2,3,3); imshow(gtSpine, []);     title('GT Spine (frame 27)');
subplot(2,3,5); imshow(prDend, []);      title('Predicted Dendrite');
subplot(2,3,6); imshow(prSpine, []);     title('Predicted Spine');
sgtitle('ML Segmentation (Decision Tree) vs Ground Truth');

figure;
imshow(valLabelPred == 1);
title('Predicted Dendrite (logical)');

figure;
imshow(valLabelPred == 2);
title('Predicted Spine (logical)');

%% LOCAL FUNCTION: DICE COEFFICIENT 
function d = diceCoef(A,B)
% Simple Dice coefficient for binary masks A and B.

A = A(:) ~= 0;
B = B(:) ~= 0;

intersectAB = sum(A & B);
d = (2 * intersectAB) / (sum(A) + sum(B) + eps);
end
